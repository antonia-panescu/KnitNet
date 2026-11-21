// H-131 reproducibility shim for NEMO's released time-seeded RNG calls.
#include <cstdlib>
#include <ctime>

extern "C" {
#include <ViennaRNA/utils/basic.h>
}

static unsigned int h131_seed() {
  const char *value = std::getenv("H131_SEED");
  return value ? static_cast<unsigned int>(std::strtoul(value, nullptr, 10)) : 42U;
}

extern "C" void __wrap_init_rand(void) {
  vrna_init_rand_seed(h131_seed());
}

extern "C" time_t __wrap_time(time_t *location) {
  const time_t value = static_cast<time_t>(1700000000U + h131_seed());
  if (location)
    *location = value;
  return value;
}
