#include <activation/ScaledSigmoid.h>
#include <cmath>

namespace dnn
{
    ScaledSigmoid::ScaledSigmoid(double min, double max) : min(min), max(max)
    {
    }

    double ScaledSigmoid::activation(double x)
    {
        double frac = 1 / (1 + std::exp(-x));
        return ScaledSigmoid::min + (ScaledSigmoid::max - ScaledSigmoid::min) * frac;
    }
    double ScaledSigmoid::activationBackwards(double x)
    {
        double frac = 1 / (1 + std::exp(-x));
        return (ScaledSigmoid::max - ScaledSigmoid::min) * frac * (1 - frac);
    }
    std::string ScaledSigmoid::getName() const
    {
        return "scaled_sigmoid";
    }
    double ScaledSigmoid::getMin() const
    {
        return ScaledSigmoid::min;
    }
    double ScaledSigmoid::getMax() const
    {
        return ScaledSigmoid::max;
    }
}