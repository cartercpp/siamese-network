//
// Created by cartercpp on 12/4/26.
//

#include "max_pooling_layer.hpp"
#include <vector>
#include <mdspan>
#include <limits>
#include <algorithm>
#include <cstddef>
#include "feature_map.hpp"

feature_map max_pooling_layer::forward(const feature_map& input)
{
    m_cachedInputRows = input.m_rows;
    m_cachedInputColumns = input.m_columns;
    m_cachedMaxIndices.clear();

    const std::size_t outputRows = (m_cachedInputRows - m_poolSize) / m_stride + 1,
                      outputColumns = (m_cachedInputColumns - m_poolSize) / m_stride + 1;

    std::vector<float> output;
    output.reserve(m_inputChannels * outputRows * outputColumns);

    for (std::size_t inputChannel = 0; inputChannel < m_inputChannels; ++inputChannel)
        for (std::size_t startRow = 0; startRow + m_poolSize <= m_cachedInputRows; startRow += m_stride)
            for (std::size_t startColumn = 0; startColumn + m_poolSize <= m_cachedInputColumns; startColumn += m_stride)
            {
                float maxValue = std::numeric_limits<float>::lowest();
                std::size_t maxIndex = 0;

                for (std::size_t iter = 0; iter < m_poolSize * m_poolSize; ++iter)
                {
                    const std::size_t row = startRow + iter / m_poolSize,
                                      column = startColumn + iter % m_poolSize;

                    const float value = std::mdspan(
                        input.m_data.data(),
                        m_inputChannels,
                        m_cachedInputRows,
                        m_cachedInputColumns
                    )[inputChannel, row, column];

                    if (value > maxValue)
                    {
                        maxValue = value;
                        maxIndex = inputChannel * m_cachedInputRows * m_cachedInputColumns
                                   + row * m_cachedInputColumns
                                   + column;
                    }
                }

                output.push_back(maxValue);
                m_cachedMaxIndices.push_back(maxIndex);
            }

    return feature_map{
                .m_data = std::move(output),
                .m_inputChannels = m_inputChannels,
                .m_rows = outputRows,
                .m_columns = outputColumns
            };
}

feature_map max_pooling_layer::backward(const feature_map& outputGradient)
{
    std::vector<float> inputGradient(m_inputChannels * m_cachedInputRows * m_cachedInputColumns, 0.0f);

    std::size_t iter = 0;
    for (const float gradient : outputGradient.m_data)
    {
        inputGradient[m_cachedMaxIndices[iter]] += gradient;
        ++iter;
    }

    return feature_map{
        .m_data = std::move(inputGradient),
        .m_inputChannels = m_inputChannels,
        .m_rows = m_cachedInputRows,
        .m_columns = m_cachedInputColumns
    };
}

max_pooling_layer::max_pooling_layer(
    std::size_t inputChannels,
    std::size_t poolSize,
    std::size_t stride
)
    : m_poolSize(poolSize),
      m_stride(stride),
      m_inputChannels(inputChannels),
      m_cachedInputRows(0),
      m_cachedInputColumns(0)
{}