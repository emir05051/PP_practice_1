#include <loss/BinaryCrossEntropy.h>

#include <MathUtils.h>

#include <algorithm>
#include <cmath>

namespace dnn
{

    std::string BinaryCrossEntropy::getName() const
    {
        return "binary_cross_entropy";
    }

    double BinaryCrossEntropy::getCostValue(const std::vector<double> &predictedOutput, const std::vector<double> &actualOutput) const
    {
        int n = predictedOutput.size();
        double sum = 0.0;
        for (int i = 0; i < actualOutput.size(); ++i)
        {
            double prob = clampProbability(predictedOutput[i]);
            sum += actualOutput[i] * log(prob) + log(1 - prob) * (1 - actualOutput[i]);
        }
        return -sum / n;
    }

    double BinaryCrossEntropy::getAccuracyValue(const std::vector<double> &predictedOutput, const std::vector<double> &actualOutput) const
    {
        int n = predictedOutput.size();
        int correct = 0;
        std::vector<double> v = std::vector(n, 0.0);
        for (int i = 0; i < n; ++i)
        {
            v[i] = predictedOutput[i] > 0.5 ? 1.0 : 0.0;
            if (v[i] == actualOutput[i])
                correct++;
        }
        return (double)correct / n;
    }

    std::vector<double> BinaryCrossEntropy::getGradient(const std::vector<double> &predictedOutput, const std::vector<double> &actualOutput) const
    {
        int n = predictedOutput.size();
        std::vector<double> g = std::vector(n, 0.0);

        for (int i = 0; i < n; ++i)
        {
            double prob = clampProbability(predictedOutput[i]);
            double top = (actualOutput[i] / prob) - ((1 - actualOutput[i]) / (1 - prob));
            g[i] = -top / n;
        }
        return g;
    }
}
