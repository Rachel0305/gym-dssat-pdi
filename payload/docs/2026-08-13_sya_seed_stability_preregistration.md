# SY canonical seed stability pre-registration

## Fixed decision rule

The canonical reference is SY seed1 under the 032_22 raw 16-action,
originIC/no-forecast contract. Additional seeds are attempted only to test
stability, not to search indefinitely for a favorable result.

- Already evaluated: seed2 (2K smoke; gate failed due to one cross-year action signature).
- Next permitted attempt: seed3 (2K smoke only).
- One final attempt, seed4, is permitted only if seed3 also fails and only after
  explicit continuation; no further seeds are allowed under this plan.

Seed3 completed its 2K smoke and passed the mechanism gate at both 1K and 2K:
five nonzero action pairs, post-DAP1 actions in all ten validation years, two
cross-year signatures, and zero transmission mismatches. It is therefore a
same-contract candidate for the next long-validation stage.

The subsequent seed3 100K run did not preserve that mechanism pass. At 25K,
50K, 75K, and 100K it had one cross-year action signature and therefore failed
the strict long-run mechanism gate. No seed3 five-scenario replay was run.

Every seed uses the same fixed PPO kwargs and the same mechanism gate. A seed
fails the smoke if any transmission check fails, or if it has fewer than three
nonzero action pairs, fewer than eight years with post-DAP1 actions, or fewer
than two cross-year action signatures.

## Reporting rule

All attempted seeds, including failures, must be reported. A successful seed
does not erase a failed seed. With seed2 and seed3 both failing their canonical
long-run path, a cross-seed claim is not currently supported. SY is reported as
a single-seed candidate with explicit failed-seed sensitivity evidence unless a
new seed budget and stopping rule are explicitly authorized.
