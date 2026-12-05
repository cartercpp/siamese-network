//
// Created by cartercpp on 12/4/26.
//

#include "convolutional_neural_network.hpp"
#include <vector>
#include <optional>
#include <cstddef>
#include "convolutional_layer.hpp"
#include "max_pooling_layer.hpp"
#include "neural_network.hpp"

std::vector<float> convolutional_neural_network::forward(const feature_map& input)
{
    feature_map map{input};
    for (std::size_t i = 0; i < m_convLayers.size(); ++i)
    {
        map = m_convLayers[i].forward(map);

        if (m_poolLayers[i])
            map = m_poolLayers[i]->forward(map);
    }

    return m_encoder.forward(map.m_data).back();
}

feature_map convolutional_neural_network::backward(const std::vector<float>& outputGradient)
{
    std::vector<float> grad{m_encoder.backward(outputGradient)};

    feature_map map{
        .m_data = std::move(grad),
        .m_inputChannels = m_outputFeatureChannels,
        .m_rows = m_outputFeatureRows,
        .m_columns = m_outputFeatureColumns
    };
    for (std::size_t i = m_convLayers.size(); i-- > 0;)
    {
        if (m_poolLayers[i])
            map = m_poolLayers[i]->backward(map);

        map = m_convLayers[i].backward(map);
    }

    return map;
}

void convolutional_neural_network::update_weights_and_biases()
{
    m_encoder.update_weights_and_biases();

    for (convolutional_layer& convLayerRef : m_convLayers)
        convLayerRef.update_weights_and_biases();
}

void convolutional_neural_network::zero_gradients()
{
    m_encoder.zero_gradients();

    for (convolutional_layer& convLayerRef : m_convLayers)
        convLayerRef.zero_gradients();
}

convolutional_neural_network::convolutional_neural_network(
    const std::vector<convolutional_layer>& convLayers,
    const std::vector<std::optional<max_pooling_layer>>& poolLayers,
    neural_network encoder,
    std::size_t outputFeatureChannels,
    std::size_t outputFeatureRows,
    std::size_t outputFeatureColumns
)
    : m_convLayers(convLayers),
      m_poolLayers(poolLayers),
      m_encoder(std::move(encoder)),
      m_outputFeatureChannels(outputFeatureChannels),
      m_outputFeatureRows(outputFeatureRows),
      m_outputFeatureColumns(outputFeatureColumns)
{}