#include <Network.h>

#include <iostream>
#include <stdexcept>

namespace dnn
{

    Network::Network(std::vector<std::tuple<std::vector<std::vector<double>>, std::vector<double>, ActivationFunction *>> layerParameters,
                     LossFunction *lossFunction)
    {
        setLossFunction(lossFunction);
        for (auto &[weights, bias, activation] : layerParameters)
        {
            Layer *layer = new Layer(layers.size(), nextSeed, weights[0].size(), weights.size(),
                                     activation);
            layer->setParameters(weights, bias);
            layers.push_back(layer);
        }
    }

    Network::~Network()
    {
        for (Layer *layer : layers)
        {
            delete layer;
        }
        delete ownedLossFunction;
    }

    Network &Network::addLayer(uint64_t inputDim, uint64_t outputDim, ActivationFunction *activationFunction)
    {
        Layer *layer = new Layer(layers.size(), nextSeed, inputDim, outputDim, activationFunction);
        layer->init();
        layers.push_back(layer);
        nextSeed++;
        return *this;
    }

    const std::vector<double> &Network::getLayerInput(uint64_t layerId) const
    {
        if (layerId == 0)
        {
            return initialInput;
        }
        Layer *layer = layers.at(layerId - 1);
        if (layer)
        {
            return layer->getActivationOutput();
        }
        return initialInput;
    }

    void Network::fullForwardPropagation(const std::vector<double> &input)
    {
        initialInput = input;
        std::vector<double> tmp = input;
        for (Layer *layer : layers)
        {
            layer->forwardPropagation(tmp);
            tmp = layer->getActivationOutput();
        }
        output = tmp;
    }

    void Network::fullBackwardPropagation(const std::vector<double> &predictedOutput, const std::vector<double> &actualOutput)
    {
        if (!ownedLossFunction)
            throw std::logic_error("No loss function");

        std::vector<double> dACurr = ownedLossFunction->getGradient(predictedOutput, actualOutput);

        for (int i = layers.size() - 1; i >= 0; i--)
        {
            Layer *currLayer = layers[i];
            currLayer->backwardPropagation(dACurr, getLayerInput(currLayer->getId()));
            dACurr = currLayer->getDPreviousLayerOutput();
        }
    }

    void Network::trainBatch(const std::vector<std::vector<double>> &inputs, const std::vector<std::vector<double>> &actualOutputs, std::size_t batchSize,
                             int epochs, double learningRate)
    {
        if (!ownedLossFunction)
            throw std::logic_error("No loss function");

        if (actualOutputs.empty() || inputs.empty() || inputs.size() != actualOutputs.size() || batchSize == 0)
            throw std::invalid_argument("inputs and actualOutputs mismatch in size or are empty or batchSize is zero");

        const std::size_t expectedInputSize = layers.front()->getWeights()[0].size();
        const std::size_t expectedOutputSize = layers.back()->getBias().size();

        for (int i = 0; i < inputs.size(); ++i)
        {
            if (inputs[i].size() != expectedInputSize || actualOutputs[i].size() != expectedOutputSize)
            {
                throw std::invalid_argument("Input or target size does not match the network architecture");
            }
        }

        costHistory.clear();
        accuracyHistory.clear();

        for (int epoch = 0; epoch < epochs; ++epoch)
        {
            double epochCost = 0.0;
            double epochAccuracy = 0.0;

            for (int i = 0; i < inputs.size(); ++i)
            {
                fullForwardPropagation(inputs[i]);
                epochCost += ownedLossFunction->getCostValue(output, actualOutputs[i]);
                epochAccuracy += ownedLossFunction->getAccuracyValue(output, actualOutputs[i]);

                fullBackwardPropagation(output, actualOutputs[i]);

                if (i % batchSize == 0 || i == inputs.size() - 1)
                {
                    for (Layer *layer : layers)
                    {
                        layer->commitToWeights(learningRate);
                    }
                }
            }

            costHistory.push_back(epochCost / inputs.size());
            accuracyHistory.push_back(epochAccuracy / inputs.size());
        }
    }

    double Network::computeAccuracy(const std::vector<std::vector<double>> &inputs, const std::vector<std::vector<double>> &actualOutputs)
    {
        if (!ownedLossFunction)
            throw std::logic_error("No loss function");

        if (actualOutputs.empty() || inputs.size() != actualOutputs.size())
            throw std::invalid_argument("inputs and actualOutputs mismatch in size or are empty");

        const std::size_t expectedInputSize = layers.front()->getWeights()[0].size();
        const std::size_t expectedOutputSize = layers.back()->getBias().size();

        for (int i = 0; i < inputs.size(); ++i)
        {
            if (inputs[i].size() != expectedInputSize || actualOutputs[i].size() != expectedOutputSize)
            {
                throw std::invalid_argument("Input or target size does not match the network architecture");
            }
        }

        double totalCorrect = 0;
        for (int i = 0; i < inputs.size(); ++i)
        {
            fullForwardPropagation(inputs[i]);
            totalCorrect += ownedLossFunction->getAccuracyValue(output, actualOutputs[i]);
        }
        return totalCorrect / (double)inputs.size();
    }

    void Network::setLossFunction(LossFunction *lossFunction)
    {
        delete this->ownedLossFunction;
        this->ownedLossFunction = lossFunction;
    }

    const LossFunction *Network::getLossFunction() const
    {
        return ownedLossFunction;
    }

    const std::vector<double> &Network::getOutput() const
    {
        return output;
    }

    const std::vector<double> &Network::getCostHistory() const
    {
        return costHistory;
    }

    const std::vector<double> &Network::getAccuracyHistory() const
    {
        return accuracyHistory;
    }

    const std::vector<Layer *> &Network::getLayers() const
    {
        return layers;
    }

    void Network::setLayers(std::vector<Layer *> newLayers)
    {
        for (Layer *layer : layers)
        {
            delete layer;
        }
        layers = std::move(newLayers);
        initialInput.clear();
        output.clear();
        costHistory.clear();
        accuracyHistory.clear();
    }

}
