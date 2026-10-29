# Frozen calendar-panel mechanism replication

Date: 2026-10-29. Target: NSW1 / NYNGAN1 price-taking solar–battery simulator. This is an eight-block descriptive mechanism panel, not a learner-promotion gate, a power-certified sample, or four-season evaluation. August 2025 remains sealed. No selector training or architecture selection is permitted.

## Dates and exposure

The pre-acquisition repository inventory checks daily/monthly raw archive names, all quality ranges, and all data CSV timestamp columns only. Acquired archive days are conservatively excluded even if never analyzed. It identifies exactly one available fresh seven-day window after the selector training cutoff and outside reserved August: activity days 2026-10-22 through 2026-10-28. The claim of no exposure is bounded to repository records, not external human knowledge. Its last interval is 2026-10-29 00:00 +10.

Fix eight consecutive seven-day activity blocks starting October 22, October 29, November 5, November 12, November 19, November 26, December 3 and December 10, 2026. The last ends December 17 00:00 +10. Run a block only after all its activity days close. At the current cutoff only block 1 is available. Do not create a monitor or acquire future blocks early. Report interim block 1 as interim; no panel-level inferential conclusion before all eight eligible blocks are accounted for. There is no outcome-dependent extension or replacement date.

## Fixed information and models

Every block has 21 preceding activity days: first 14 fit the existing ridge forecaster (alpha100, horizon72); next7 provide causal context. The selectors themselves are frozen saved FQI, advantage-FQI and q24_gap models, all seeds42/43/44. Fit no selector, choose no checkpoint. The forecaster refit is the same fixed rolling-origin procedure, not hyperparameter selection: first14 days only, no refit on context/test, origins ensure training targets precede training cutoff. Terminal mark and its observation feature use the same first14-day price median for every compared policy. Model fitted-information cutoff is June30,2025, with July and later development exposure separately excluded. Contemporary operational replication is not a simulation of a policy specified before those development decisions.

Use the existing plant, causal context features, action tie rule, expert implementations, capacity20MWh, power10MW, connection15MW, reserve4MW, efficiencies0.95 and throughput cost1AUD/MWh. Use the same issued forecast/market inputs for every policy. Dispatch SCADA is scaled20/102 and negative measurements clipped as in the existing experiment; record counts, never claim available solar. IID requests are synthetic, probability1/96. Each block/path RNG is SeedSequence([20261029, block_index_zero_based, path_seed]) for paths1701/1702/1703. All methods share those paths. Fit randomness and activation randomness are distinct from market blocks.

## Acquisition and missingness

Use daily official AEMO DispatchIS/SCADA archives. Existing warm-up caches may be reused; record all raw archive hashes/URLs. Reject the entire block on missing archives, missing or duplicate non-intervention prices/SCADA, nonfinite signals or a non-exact five-minute grid. No interpolation, favorable-day removal or replacement dates. Archive unavailability is recorded as unavailable, not a policy loss. Transport failure may be recorded and retried later for exactly the same dates, never replaced. Do not inspect outcomes before the lock. No monthly fallback silently enlarges acquisition to future panel days.

## Execution and accounting

One worker. For each block, execute fixed joint baseline on paths1701,1702,1703 first, then each family in FQI/advantage/ranker order, seeds42,43,44, paths1701,1702,1703. Use one exact-key planning cache with fixed query order for numerical tie consistency. Cap total unique planner queries at100,000 per block; record incomplete if hit, never choose a result-dependent subset.

On every learned-policy visited state compute A_full=u+V_joint_next−V_joint_current, with complete remaining-week joint continuation on the same realized path and zero terminal shaped value. Use the existing signed-advantage graph. H=1,12,24 use the corresponding prefixes. These are hindsight diagnostic values, not causal learning labels or a deployable oracle. Every episode must reconcile with its physical marked value difference within1e-6AUD before interpretation.

Primary economic summary: equal seed/path average within each method/block, then equal block average of untrimmed marked AUD differences from joint. Primary mechanism summaries: per-block H24 signed sum minus full signed sum; per-block opposite-sign fraction among remaining-horizon>=24, |A_full|>1AUD and |A_H24|>1e-6AUD. Give numerators/denominators and undefined status when denominator0. Record gross positive/negative contributions and cancellation; gross negative values are not recoverable profit. Give every seed/path result; do not match independent learners by their numeric seed. No p-values, significance-driven stopping, or stable CVaR claim from one week. Block dependence, nonstationarity and eight blocks limit inference even at completion.

## Verification

Freeze config, protocol, exposure inventory, model files and complete numerical dependencies before first new acquisition. Persist raw manifests, quality, forecast/model metadata, all trajectories/choice scores/query records, solver bank, suffix graph and interval advantages. Independently audit raw-formula physics, first/last timestamp and cadence, matching exogenous paths, issued forecasts and solver success, model predictions/greedy choices on saved observations, source hashes, graph Bellman edges, prefixes and per-episode reconciliation. Preserve failures and amendments. Prior July results, promotion failures and artifacts remain unchanged.
