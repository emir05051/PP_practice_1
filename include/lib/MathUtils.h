#pragma once

#include <vector>
#include <algorithm>
namespace dnn
{

    double dotProduct(const std::vector<double> &a, const std::vector<double> &b);

    double sum(const std::vector<double> &values);

    // Encodes value as a one-hot vector of numClasses elements: the element at index value is 1.0
    // and every other element is 0.0. Throws std::out_of_range if value is negative or >= numClasses.
    std::vector<double> encodeAsOneHot(double value, std::size_t numClasses);

    template <typename T>
    std::vector<double> normalize(const std::vector<T> &values)
    {
        int maxValue = *std::max_element(values.begin(), values.end());
        std::vector<double> normalized;
        for (T value : values)
        {
            normalized.push_back((double)value / maxValue);
        }
        return normalized;
    }

    template <typename T>
    std::vector<double> normalize(const std::vector<T> &values, int maxValue)
    {
        std::vector<double> normalized;
        for (T value : values)
        {
            normalized.push_back((double)value / maxValue);
        }
        return normalized;
    }

}
