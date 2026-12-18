# Adversarial review of the candidate

This is an internal methods review, not external peer review. It identifies objections that could change a paper's conclusion and the evidence available to evaluate them.

## Major objections

**Does the task have any headroom?** A language model could fail to improve on e4 because nearly every reasonable action ties. Compare every shared pawn move, the two-action oracle, a grouped out-of-fold ridge policy and limited search. The ridge policy improves by 1.25 points using the back rank alone. It benefits from labeled training data and demonstrates headroom under engine scoring. It does not establish a general ranking of reasoning systems.

**Does the evaluator choose the winner?** The two search depths share at least one best action on only 375 of 959 shuffled boards. Use score differences as the main quantity. Report valid-only comparisons, the full depth-12 census, paired forced-root searches and a second implementation with neural evaluation disabled. Engine relatives are correlated judges. Stockfish WDL is a proxy and cannot be translated into expected wins by humans or the tested agents.

**Is the departure analysis circular?** The default and stress analysis were developed after seeing pilot moves. Selecting e4 failures guarantees opportunity to improve and makes regression to the mean likely. Only 27 of 43 selected boards also cross 100 cp at depth 12. Compare the full census separately. The two-candidate panel manipulates order within board, balances direction of the engine preference and omits the position ID. It estimates discrimination on selected boards. It cannot identify memorization.

**Can failures of serialization masquerade as weak play?** Keep invalid answers in the end-to-end loss. Report paired legal-only results and missing legal lists. Distinguish strict one-shot outputs from the more permissive BAML game parser and retries. Neither a switch nor a failure to switch proves the model processed the board. Caching, stochasticity and shared provider templates can affect all conditions.

**Are the observations independent?** No. Two colors and two opponents from the same start stay together. All 32 shuffled blocks share only four orthodox repeats per cell. The bootstrap draws one control mean per cell per draw. A synthetic regression test checks that copying shuffled observations does not make control uncertainty disappear. Repetition on #518 does not create additional orthodox positions. Model versions and joint service load are unobserved sources of correlation.

**Do early endings change the comparison?** Report scheduled full games separately. A checkmate before the cap is terminal. Reaching 16 plies in an ongoing capped opening is censored. The primary available-window estimate uses only observed decisions and averages within games before averaging cells. Report complete windows and signed score changes alongside it. Later positions are downstream of earlier play and ceiling or floor effects can reverse the gap. No survival correction can recover unplayed decisions without assumptions.

**Did protocol details drift?** The live guard checks body, route, returned identity and quota. Transport interruptions changed throughput and dispatch timing. Raw game logs inherit a general runner default of 32,768 for the token field. The metering guard validated a 512-token request with reasoning off, which is the recorded study setting. Some reported completion counts exceed that request. We retain the deviations and distinguish requested from observed compute. Four metered Haiku responses outside completed turns arose at interrupted checkpoints. They remain in usage totals. A date and an endpoint name cannot verify a provider's weights.

**Can an anonymous reviewer reproduce this?** The review bundle verifies input hashes, ordered prompts, all prospective positions, trial outcomes, engine-score coverage, paired contrasts, cross-fit predictions, variant controls, compressed datasets and rating fits. A clean rerun requires installation of the listed dependencies. Fresh provider calls will not reproduce exact generations. The smaller CSV deposit excludes third-party records. Source hashes for excluded material are audit aids, not substitutes for unrestricted access.

## Decision

The defensible contribution is a controlled test of improvement over a strong default, evidence that simple adaptive policies can exploit remaining headroom, and an audit of evaluation sensitivity. The present pilot covers two dated interfaces and is unsuitable for ranking frontier families, proving training contamination, or claiming that observed reasoning traces explain decisions. A full submission still needs named-author review, rights clearance and a venue-compliant anonymous access path.
