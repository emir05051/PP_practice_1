#include <MathUtils.h>

#include <stdexcept>
#include <string>
#include <algorithm>

namespace dnn
{

    std::vector<double> encodeAsOneHot(double value, std::size_t numClasses)
    {
        if (value < 0.0 || value >= static_cast<double>(numClasses))
        {
            throw std::out_of_range("encodeAsOneHot: value " + std::to_string(value) + " is out of range for " +
                                    std::to_string(numClasses) + " classes");
        }

        std::vector<double> encoded(numClasses, 0.0);
        encoded[static_cast<std::size_t>(value)] = 1.0;
        return encoded;
    }

    double dotProduct(const std::vector<double> &a, const std::vector<double> &b)
    {
        if (a.size() != b.size())
            return 0.0;
        double dot_product = 0;
        for (int i = 0; i < a.size(); ++i)
        {
            dot_product += a.at(i) * b.at(i);
        }
        return dot_product;
    }

    double sum(const std::vector<double> &values)
    {
        double sum = 0;
        for (double v : values)
        {
            sum += v;
        }
        return sum;
    }

}
