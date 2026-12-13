#pragma once

#include <limits>

struct ThermwatchSample {
    double timestamp = std::numeric_limits<double>::quiet_NaN();
    double watts = std::numeric_limits<double>::quiet_NaN();
    double readGBs = std::numeric_limits<double>::quiet_NaN();
    double writeGBs = std::numeric_limits<double>::quiet_NaN();
    double ch0GBs = std::numeric_limits<double>::quiet_NaN();
    double ch1GBs = std::numeric_limits<double>::quiet_NaN();
};

ThermwatchSample readThermwatch();
