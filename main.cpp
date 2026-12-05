#include <iostream>
#include <format>
#include <vector>
#include <thread>
#include <chrono>
#include <stop_token>
#include <random>
#include "convolutional_neural_network.hpp"
#include "siamese_network.hpp"
#include "handwritten_digits.hpp"

int main()
{
    siamese_network model(
        convolutional_neural_network(
            {
                convolutional_layer(1, 8, 3, 1, 1, 0.001f),
                convolutional_layer(8, 16, 3, 1, 1, 0.001f)
            },
            {
                max_pooling_layer(8, 2, 2),
                max_pooling_layer(16, 2, 2)
            },
            neural_network({784, 64, 16}, 0.001f),
            16, 7, 7
        ),
        2.0f, // distance margin
        1.0f // similarity threshold
    );

    std::cout << "\033[?25h";

    std::mt19937_64 rng{std::random_device{}()};
    std::uniform_int_distribution<int> digitDist(0, 9),
                                       exampleDist(0, 9);
    std::uniform_real_distribution<double> dist(0, 1);

    std::jthread thr{[&](std::stop_token st) {
        while (!st.stop_requested())
        {
            int digitA, digitB;

            for (int iter = 0; iter < 10; ++iter)
            {
                digitA = digitDist(rng);
                digitB = [&]() {
                    int digit = digitDist(rng);

                    while (digit == digitA)
                        digit = digitDist(rng);

                    return digit;
                }();

                model.train(
                    feature_map(handwrittenDigits[digitA][exampleDist(rng)], 1, 28, 28),
                    feature_map(handwrittenDigits[digitB][exampleDist(rng)], 1, 28, 28),
                    false
                );

                model.train(
                    feature_map(handwrittenDigits[digitA][exampleDist(rng)], 1, 28, 28),
                    feature_map(handwrittenDigits[digitA][exampleDist(rng)], 1, 28, 28),
                    true
                );
            }

            if (dist(rng) < 0.5)
                digitA = digitB = digitDist(rng);
            else
            {
                digitA = digitDist(rng);
                digitB = digitDist(rng);
            }

            const std::vector<float>& imageA{handwrittenDigits[digitA][exampleDist(rng)]};
            const std::vector<float>& imageB{handwrittenDigits[digitB][exampleDist(rng)]};

            const bool similar = model.predict(
                feature_map(imageA, 1, 28, 28),
                feature_map(imageB, 1, 28, 28)
            );

            std::cout << "\033[2J\033[H";

            const auto drawRow = [](const std::vector<float>& image, int row)
            {
                for (int column = 0; column < 28; ++column)
                {
                    const int top = static_cast<int>(
                        image[row * 28 + column] * 255
                    );

                    const int bottom = static_cast<int>(
                        image[(row + 1) * 28 + column] * 255
                    );

                    std::cout << std::format(
                        "\033[38;2;{0};{0};{0}m"
                        "\033[48;2;{1};{1};{1}m▀",
                        top, bottom
                    );
                }

                std::cout << "\033[0m";
            };

            std::cout << "          IMAGE A                     IMAGE B\n\n";

            for (int row = 0; row < 28; row += 2)
            {
                drawRow(imageA, row);
                std::cout << "    ";
                drawRow(imageB, row);
                std::cout << '\n';
            }

            std::cout << "\n";

            if (similar)
                std::cout << "                       \033[1;32mSAME";
            else
                std::cout << "                     \033[1;31mDIFFERENT";

            std::cout << "\033[0m" << std::flush;
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }};
    std::cin.get();
}