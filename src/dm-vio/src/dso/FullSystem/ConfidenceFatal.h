#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace dso
{
namespace confguard
{

// Abort when the matcher confidence required by setting_priorConfidenceScore is missing, instead of silently reverting to unranked priors.
[[noreturn]] inline void fatal(const char* fmt, ...)
{
  fprintf(stderr,
          "\n"
          "================================================================================\n"
          "[PriorConfidenceScore] FATAL: RoMa confidence is unavailable or unusable.\n"
          "--------------------------------------------------------------------------------\n");
  va_list args;
  va_start(args, fmt);
  vfprintf(stderr, fmt, args);
  va_end(args);
  fprintf(stderr,
          "\n"
          "--------------------------------------------------------------------------------\n"
          "setting_priorConfidenceScore is enabled, so every match needs a confidence value.\n"
          "The matcher must fill mconf_rgb and run with the same MatchCrossSpectralPair.srv\n"
          "this node was built against (restart the matcher after rebuilding).\n"
          "Set ODDEYE_PRIOR_CONFIDENCE_SCORE=0 to run without confidence ranking.\n"
          "================================================================================\n");
  fflush(stderr);
  fflush(stdout);
  std::abort();
}

}  // namespace confguard
}  // namespace dso
