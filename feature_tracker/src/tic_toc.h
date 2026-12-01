#pragma once

#include <ctime>
#include <cstdlib>
#include <chrono>

#ifdef VINS_STANDALONE
namespace vins_frontend {
#endif

class TicToc
{
  public:
    TicToc()
    {
        tic();
    }

    void tic()
    {
        start = std::chrono::system_clock::now();
    }

    double toc()
    {
        end = std::chrono::system_clock::now();
        std::chrono::duration<double> elapsed_seconds = end - start;
        return elapsed_seconds.count() * 1000;
    }

  private:
    std::chrono::time_point<std::chrono::system_clock> start, end;
};

#ifdef VINS_STANDALONE
} // namespace vins_frontend
#endif
