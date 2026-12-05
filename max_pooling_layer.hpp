//
// Created by cartercpp on 12/4/26.
//

#pragma once

#include <vector>
#include <cstddef>
#include "feature_map.hpp"

class max_pooling_layer
{
public:

    // CONSTRUCTORS

    explicit max_pooling_layer(
        std::size_t inputChannels,
        std::size_t poolSize,
        std::size_t stride
    );

    // METHODS

    feature_map forward(const feature_map& input);
        //pre(input.m_inputChannels == m_inputChannels);

    feature_map backward(const feature_map& outputGradient);
        //pre(outputGradient.m_inputChannels == m_inputChannels);

private:

    std::vector<std::size_t> m_cachedMaxIndices;
    std::size_t m_poolSize,
                m_stride,
                m_inputChannels,
                m_cachedInputRows,
                m_cachedInputColumns;
};