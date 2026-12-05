//
// Created by cartercpp on 12/4/26.
//

#include "convolutional_layer.hpp"
#include <vector>
#include <mdspan>
#include <random>
#include <ranges>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "feature_map.hpp"

float convolutional_layer::Relu(float x) noexcept
{
    return (x > 0.0f) ? x : 0.0f;
}

float convolutional_layer::ReluDerivative(float x) noexcept
{
    return (x > 0.0f) ? 1.0f : 0.0f;
}

feature_map convolutional_layer::forward(const feature_map& input)
{
    m_cachedInputRows = input.m_rows;
    m_cachedInputColumns = input.m_columns;

    const std::size_t outputRows = (m_cachedInputRows + 2 * m_padding - m_filterSize) / m_stride + 1,
                      outputColumns = (m_cachedInputColumns + 2 * m_padding - m_filterSize) / m_stride + 1;

    std::vector<float> output;
    output.reserve(m_filters * outputRows * outputColumns);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t paddedRow = 0; paddedRow + m_filterSize <= m_cachedInputRows + m_padding * 2; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_filterSize <= m_cachedInputColumns + m_padding * 2; paddedColumn += m_stride)
            {
                float activationValue = m_filterBiases[filter];

                for (std::size_t iter = 0; iter < m_filterSize * m_filterSize; ++iter)
                {
                    const auto row = static_cast<std::ptrdiff_t>(paddedRow) - static_cast<std::ptrdiff_t>(m_padding)
                                     + static_cast<std::ptrdiff_t>(iter / m_filterSize);

                    const auto column = static_cast<std::ptrdiff_t>(paddedColumn) - static_cast<std::ptrdiff_t>(m_padding)
                                        + static_cast<std::ptrdiff_t>(iter % m_filterSize);

                    if ((row < 0) || (row >= m_cachedInputRows) || (column < 0) || (column >= m_cachedInputColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        const float pixel = std::mdspan(
                            input.m_data.data(),
                            m_inputChannels,
                            m_cachedInputRows,
                            m_cachedInputColumns
                        )[inputChannel, row, column];

                        const float weight = std::mdspan(
                            m_filterWeights.data(),
                            m_filters,
                            m_inputChannels,
                            m_filterSize,
                            m_filterSize
                        )[filter, inputChannel, iter / m_filterSize, iter % m_filterSize];

                        activationValue += pixel * weight;
                    }
                }

                activationValue = Relu(activationValue);
                output.push_back(activationValue);
            }

    m_cachedInput = input.m_data;
    m_cachedOutput = output;

    return feature_map{
                .m_data = std::move(output),
                .m_inputChannels = m_filters,
                .m_rows = outputRows,
                .m_columns = outputColumns
            };
}

feature_map convolutional_layer::backward(const feature_map& outputGradient)
{
    const std::size_t outputRows = outputGradient.m_rows,
                      outputColumns = outputGradient.m_columns;

    std::vector<float> inputGradient(m_inputChannels * m_cachedInputRows * m_cachedInputColumns, 0.0f);

    for (std::size_t filter = 0; filter < m_filters; ++filter)
        for (std::size_t paddedRow = 0; paddedRow + m_filterSize <= m_cachedInputRows + m_padding * 2; paddedRow += m_stride)
            for (std::size_t paddedColumn = 0; paddedColumn + m_filterSize <= m_cachedInputColumns + m_padding * 2; paddedColumn += m_stride)
            {
                const float activationValue = std::mdspan(
                    m_cachedOutput.data(),
                    m_filters,
                    outputRows,
                    outputColumns
                )[filter, paddedRow / m_stride, paddedColumn / m_stride];

                float preactivationGradient = std::mdspan(
                    outputGradient.m_data.data(),
                    m_filters,
                    outputRows,
                    outputColumns
                )[filter, paddedRow / m_stride, paddedColumn / m_stride] * ReluDerivative(activationValue);

                if (preactivationGradient == 0.0f)
                    continue;

                m_filterBiasGradients[filter] += preactivationGradient;

                for (std::size_t iter = 0; iter < m_filterSize * m_filterSize; ++iter)
                {
                    const auto row = static_cast<std::ptrdiff_t>(paddedRow) - static_cast<std::ptrdiff_t>(m_padding)
                                     + static_cast<std::ptrdiff_t>(iter / m_filterSize);

                    const auto column = static_cast<std::ptrdiff_t>(paddedColumn) - static_cast<std::ptrdiff_t>(m_padding)
                                        + static_cast<std::ptrdiff_t>(iter % m_filterSize);

                    if ((row < 0) || (row >= m_cachedInputRows) || (column < 0) || (column >= m_cachedInputColumns))
                        continue;

                    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
                    {
                        const float pixel = std::mdspan(
                            m_cachedInput.data(),
                            m_inputChannels,
                            m_cachedInputRows,
                            m_cachedInputColumns
                        )[inputChannel, row, column];

                        const float weight = std::mdspan(
                            m_filterWeights.data(),
                            m_filters,
                            m_inputChannels,
                            m_filterSize,
                            m_filterSize
                        )[filter, inputChannel, iter / m_filterSize, iter % m_filterSize];

                        std::mdspan(
                            inputGradient.data(),
                            m_inputChannels,
                            m_cachedInputRows,
                            m_cachedInputColumns
                        )[inputChannel, row, column] += preactivationGradient * weight;

                        std::mdspan(
                            m_filterWeightGradients.data(),
                            m_filters,
                            m_inputChannels,
                            m_filterSize,
                            m_filterSize
                        )[filter, inputChannel, iter / m_filterSize, iter % m_filterSize] += preactivationGradient * pixel;
                    }
                }
            }

    return feature_map{
                .m_data = std::move(inputGradient),
                .m_inputChannels = m_inputChannels,
                .m_rows = m_cachedInputRows,
                .m_columns = m_cachedInputColumns
            };
}

void convolutional_layer::update_weights_and_biases()
{
    for (std::size_t i = 0; i < m_filterWeights.size(); ++i)
    {
        m_filterWeights[i] -= m_learningRate * m_filterWeightGradients[i];
        m_filterWeightGradients[i] = 0.0f;
    }

    for (std::size_t i = 0; i < m_filters; ++i)
    {
        m_filterBiases[i] -= m_learningRate * m_filterBiasGradients[i];
        m_filterBiasGradients[i] = 0.0f;
    }
}

void convolutional_layer::zero_gradients()
{
    std::ranges::for_each(m_filterWeightGradients, [](float& gradientRef){gradientRef = 0.0f;});
    std::ranges::for_each(m_filterBiasGradients, [](float& gradientRef){gradientRef = 0.0f;});
}

convolutional_layer::convolutional_layer(
    std::size_t inputChannels,
    std::size_t filters,
    std::size_t filterSize,
    std::size_t padding,
    std::size_t stride,
    float learningRate
)
    : m_filterWeights(filters * inputChannels * filterSize * filterSize),
      m_filterWeightGradients(m_filterWeights.size(), 0.0f),
      m_filterBiases(filters, 0.0f),
      m_filterBiasGradients(filters, 0.0f),
      m_learningRate(learningRate),
      m_inputChannels(inputChannels),
      m_filters(filters),
      m_filterSize(filterSize),
      m_padding(padding),
      m_stride(stride),
      m_cachedInputRows(0),
      m_cachedInputColumns(0)
{
    std::mt19937 generator(std::random_device{}());

    const float standardDeviation = std::sqrtf(
        2.0f / static_cast<float>(inputChannels * filterSize * filterSize)
    );

    std::normal_distribution<float> distribution(0.0f, standardDeviation);

    for (float& weight : m_filterWeights)
        weight = distribution(generator);
}