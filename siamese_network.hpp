//
// Created by cartercpp on 12/4/26.
//

#pragma once

#include "feature_map.hpp"
#include "convolutional_neural_network.hpp"

class siamese_network
{
public:

    // CONSTRUCTORS

    explicit siamese_network(
        convolutional_neural_network encoder,
        float distanceMargin,
        float similarityThreshold
    );

    // METHODS

    void train(const feature_map& imageA, const feature_map& imageB, bool similar);
        //pre(imageA.m_inputChannels == imageB.m_inputChannels)
        //pre(imageA.m_rows == imageB.m_rows)
        //pre(imageA.m_columns == imageB.m_columns);

    bool predict(const feature_map& imageA, const feature_map& imageB);

private:

    convolutional_neural_network m_encoder;
    float m_distanceMargin,
          m_similarityThreshold;
};