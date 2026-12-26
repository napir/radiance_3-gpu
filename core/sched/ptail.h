#pragma once
/* Prompt-tail prefill, core side (rad_runtime.h, rad_prefill_tail_register). The plugin registers
 * its rows and cone; the scheduler turns them into the threshold the batch builder applies
 * (set_skip_rows), after it has started marking partial snapshots, so no step skips before the
 * snapshots it writes can be marked. */
#include <cstdint>

namespace rad::ptail {
int64_t registered_rows();       /* the plugin's skip distance, 0: off */
int64_t cone();                  /* the plugin's exactness cone, 0: off */
int64_t skip_rows();             /* the threshold the builder applies, 0: no step skips */
void    set_skip_rows(int64_t rows);
}  /* namespace rad::ptail */
