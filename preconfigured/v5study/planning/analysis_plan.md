# Experimental specification for the V5 extension

Recorded in the working project before the new test results were available. This is an internal analysis plan, not an external preregistration. The focus on Real-IAD at 1,100 parts/s and 20 ms was chosen because it was the only V3 setting with a resolved queue-aware gain over its development-selected fixed comparator. The held-out image pool has been used in earlier editions of the study.

## Question and policies

Does observing the current link backlog add value once a station can mix all-five and partial starts without observing that backlog? The primary reference is the published V3 rule frozen for each operating condition. The stronger new comparator decides the first group using a predefined staging probability and an exogenous pseudorandom value per presentation. All five workers and the controller are assumed to observe a common enrollment identifier for local start. A product-dependent fixed or greedy first group, an all-five action and a charged conditional poll are available exactly as in V3. No fitted camera score, timing sample, label, or contemporaneous link state enters the comparator's choice between the two first groups.

For each of the 12 Real-IAD cells (250, 900, or 1,100 parts/s by 5, 10, 15, or 20 ms), include all-five and 20 staging probabilities in 0.05 increments for each of the two archived group rules (41 candidates). Select the lowest V3 reference loss under the original eight-seed development thresholds and freeze before fresh test traffic. Include a distinct comparator using the V3 selected stage type and development-estimated activation frequency, with independent per-presentation first-group choices. Unqualified cells retain their status. The existing independent-erasure bound rejects all 12 MANTA-Tiny settings at the frozen cutoff and yield floor.

## Paired evaluation

Use 40 fresh paired traffic seeds 740000 through 740039, the existing held-out Real-IAD image pool, 500 warm-up and 3,000 scored arrivals per seed and cell. The 120,000 scored presentations per cell repeat part images. For nominal local initially activated rules, report positive improvement as J_open-loop minus J_V3, with beta=5, gamma=.10, lambda=.25, plus per-arm timely good yield, defective escape, timeout and wire bytes. The primary cell has its own pointwise 95% interval from 10,000 whole-seed bootstrap resamples, pooling numerator/denominator counts. Report a separate simultaneous family of 12 local cost differences. Report numeric limits alongside test rates. Cost superiority and qualification are distinct questions.

Test 8- and 32-byte initial commands with 0.25 ms outbound delay at 1,100/s, 10 and 20 ms. Contrast the V3 queue rule with (i) a locally preprogrammed comparator, and (ii) the same comparator subject to the same in-band charge. These are fixed, modeled effective command footprints and service paths. Report these secondary sensitivity contrasts as pointwise.

## Mechanism control

At the primary local-start condition, pair consecutive fresh seed IDs into 20 disjoint pairs. Swap each pair's complete 3,500-event sequence of live V3 first-group actions, retaining each target stream's own images, product-specific groups, arrival times, compute time draws and report erasures. This replay of another stream's actions exactly preserves the aggregate action counts and the collection of within-trace sequences while breaking alignment to the target's contemporaneous queue. It is an offline diagnostic. Estimate J_swapped minus J_live by resampling entire two-seed pairs, 10,000 times. No additional screening or threshold changes follow evaluation.

## Additional image-pool sensitivity

Before inspecting the new test endpoint, add a primary-only check of sensitivity to the particular benchmark parts. Resample whole five-view test parts with replacement within product and label, preserving the stratum counts; generate 400 image pools. Conditional on each frozen rule and the same 12 new traffic paths (760000 through 760011, 500 warm-ups and 2,000 scored arrivals), rerun both local-start schedulers on each pool. Use the central 95% of per-pool paired differences. These ranges address the empirical image distribution conditional on fitted scores and traffic paths. They are distinct from the main traffic-seed intervals and from a test on new factories or production lots.
