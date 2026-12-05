cmake_minimum_required(VERSION 4.4)
project(SiameseNetwork)

set(CMAKE_CXX_STANDARD 26)

add_executable(SiameseNetwork main.cpp
        neural_network.hpp
        neural_network.cpp
        feature_map.hpp
        convolutional_layer.hpp
        convolutional_layer.cpp
        max_pooling_layer.hpp
        max_pooling_layer.cpp
        convolutional_neural_network.hpp
        convolutional_neural_network.cpp
        siamese_network.hpp
        siamese_network.cpp
)
