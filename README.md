# Siamese Network

A siamese network built from scratch in modern C++ (C++26) — no external ML libraries. A single convolutional encoder, run on both images of a pair with shared weights, maps each 28×28 handwritten digit into a 16-dimensional embedding; training pulls embeddings of the same digit together and pushes different digits apart. A live terminal demo trains it continuously and shows random pairs side by side with a SAME / DIFFERENT verdict.

## How it works

- **siamese_network** — holds one `convolutional_neural_network` encoder, a distance margin (2.0 in the demo), and a similarity threshold (1.0). `predict` encodes both images and calls them the same digit when the Euclidean distance between the embeddings is at or below the threshold.
- **Contrastive loss** — `train` encodes both images and backpropagates the contrastive gradient by hand. A similar pair gets the gradient (a − b), pulling the embeddings together. A dissimilar pair inside the margin gets ((d − margin) / d) · (a − b), pushing them apart with a force that fades to zero at the margin; beyond the margin the gradient is zero. The two branches' gradients are negatives of each other, both are backpropagated into the shared encoder, and the weights update once, after both have accumulated.
- **convolutional_neural_network** — the encoder: convolutional layers with an optional max pooling layer after each, then the final feature map is flattened into a fully connected MLP. The demo configuration is conv 1 → 8 and 8 → 16 channels (3×3 filters, stride 1, padding 1), 2×2 max pooling after each convolution (28×28 → 14×14 → 7×7), then an MLP 784 → 64 → 16, learning rate 0.001 throughout. The 16 outputs are the embedding.
- **Training pairs** — the demo loop samples pairs on the fly from the 100 embedded digits: each cycle trains on five dissimilar pairs (two different digits) and five similar pairs (two examples of one digit), then tests the network on a fresh random pair.
- **handwritten_digits.hpp** — the dataset: 100 synthetic handwritten digits drawn programmatically as pen strokes (10 examples of each digit 0–9, varied by rotation, slant, scale, and stroke width), 28×28 grayscale normalized to [0, 1]. Not MNIST.

## Build and run

Requires CMake and a C++26 compiler.

```bash
cmake -B build
cmake --build build
./build/SiameseNetwork
```

The demo trains in a background thread and redraws the latest pair every 250 ms as true-color half blocks. Press Enter to stop.

## Files

- `main.cpp` — builds the demo network, the pair-sampling training loop, and the terminal display
- `siamese_network.hpp/.cpp` — the siamese wrapper: shared-encoder forward passes, contrastive gradients, threshold prediction
- `convolutional_neural_network.hpp/.cpp` — the encoder: the conv/pool stack and MLP head, with forward/backward wiring
- `convolutional_layer.hpp/.cpp` — multi-channel convolution with full backpropagation
- `max_pooling_layer.hpp/.cpp` — max pooling with backpropagation
- `neural_network.hpp/.cpp` — the fully connected MLP used as the encoder head
- `feature_map.hpp` — the channels × rows × columns tensor passed between layers
- `handwritten_digits.hpp` — the 100 synthetic digit images
