//
// Created by cartercpp on 12/4/26.
//

#pragma once

#include <vector>
#include <mdspan>
#include <cstddef>
#include "feature_map.hpp"

class convolutional_layer
{
public:

    // CONSTRUCTORS

    explicit convolutional_layer(
        std::size_t inputChannels,
        std::size_t filters,
        std::size_t filterSize,
        std::size_t padding,
        std::size_t stride,
        float learningRate
    );

    // METHODS

    feature_map forward(const feature_map& input);
        //pre(input.m_inputChannels == m_inputChannels);

    feature_map backward(const feature_map& outputGradient);
        //pre(outputGradient.m_inputChannels == m_filters);

    void update_weights_and_biases();
    void zero_gradients();

private:

    static float Relu(float x) noexcept;
    static float ReluDerivative(float x) noexcept;

    std::vector<float> m_filterWeights,
                       m_filterWeightGradients,
                       m_filterBiases,
                       m_filterBiasGradients,
                       m_cachedInput,
                       m_cachedOutput;
    float m_learningRate;
    std::size_t m_inputChannels,
                m_filters,
                m_filterSize,
                m_padding,
                m_stride,
                m_cachedInputRows,
                m_cachedInputColumns;
};