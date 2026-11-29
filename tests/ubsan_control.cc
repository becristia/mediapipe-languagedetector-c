#include <climits>

int main() {
  volatile int maximum = INT_MAX;
  volatile int overflow = maximum + 1;
  (void)overflow;
  return 0;
}
