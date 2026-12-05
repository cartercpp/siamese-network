//
// Created by cartercpp on 12/4/26.
//

#include "siamese_network.hpp"
#include "feature_map.hpp"
#include "convolutional_neural_network.hpp"
#include <vector>
#include <ranges>
#include <algorithm>
#include <utility>
#include <cmath>

void siamese_network::train(const feature_map& imageA, const feature_map& imageB, bool similar)
{
    const std::vector<float> imageAEmbedding{m_encoder.forward(imageA)},
                             imageBEmbedding{m_encoder.forward(imageB)};

    const float distance = [&]() {
        float squaredDistance = 0.0f;

        for (std::size_t i = 0; i < imageAEmbedding.size(); ++i)
            squaredDistance += std::powf(imageAEmbedding[i] - imageBEmbedding[i], 2);

        return std::sqrtf(squaredDistance);
    }();

    const std::vector<float> gradientA = [&]() {
        std::vector<float> vec(imageAEmbedding.size(), 0.0f);

        if (similar)
        {
            for (std::size_t i = 0; i < imageAEmbedding.size(); ++i)
                vec[i] = imageAEmbedding[i] - imageBEmbedding[i];
        }
        else if (distance < m_distanceMargin)
            for (std::size_t i = 0; i < imageAEmbedding.size(); ++i)
                vec[i] = (distance - m_distanceMargin) / std::max(distance, 1e-8f)
                            * (imageAEmbedding[i] - imageBEmbedding[i]);

        return vec;
    }();

    const std::vector<float> gradientB = [&gradientA]() {
        std::vector<float> vec{gradientA};
        std::ranges::for_each(vec, [](float& gradientRef){gradientRef = -gradientRef;});
        return vec;
    }();

    m_encoder.backward(gradientB);
    m_encoder.forward(imageA);
    m_encoder.backward(gradientA);
    m_encoder.update_weights_and_biases();
}

bool siamese_network::predict(const feature_map& imageA, const feature_map& imageB)
{
    const std::vector<float> imageAEmbedding{m_encoder.forward(imageA)},
                             imageBEmbedding{m_encoder.forward(imageB)};

    const float distance = [&]() {
        float squaredDistance = 0.0f;

        for (std::size_t i = 0; i < imageAEmbedding.size(); ++i)
            squaredDistance += std::powf(imageAEmbedding[i] - imageBEmbedding[i], 2);

        return std::sqrtf(squaredDistance);
    }();

    return distance <= m_similarityThreshold;
}

siamese_network::siamese_network(
    convolutional_neural_network encoder,
    float distanceMargin,
    float similarityThreshold
)
    : m_encoder(std::move(encoder)),
      m_distanceMargin(distanceMargin),
      m_similarityThreshold(similarityThreshold)
{}