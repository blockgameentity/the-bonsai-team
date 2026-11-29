--!strict
-- bonsai-team v0.2.0: deterministic 8-worker collective-intelligence orchestration in Luau.
--
-- Design principles (empirically grounded, general-purpose per renai AGENTS.md §27.2):
--   1. Deterministic orchestration in code: Luau owns role assignment, fan-out, answer/finding
--      extraction, clustering, minority-solution flagging, and Round-2 verification dispatch.
--      The orchestrator spends its tokens on synthesis, verification, editing, and testing —
--      not on planning splits or manual bookkeeping.
--   2. Eight-worker parallelism: every mode fans out 8 orthogonal specialists simultaneously to
--      saturate the 8-lane NInfer server without queueing.
--   3. Evidence over majority vote: `synthesize` preserves and highlights high-evidence minority
--      answers/findings (especially counterexamples, boundary proofs, and falsification checks),
--      and `verify_claims` launches an adversarial falsifier/verifier wave to settle splits.
--   4. Adaptive budgets: per-mode token budgets match task depth without starving synthesis.
--   5. Recursion guard: workers share the parent's tool registry, so nested team/verify spawns
--      are refused while an active wave is still running.

local REVIEW_LENSES = {
	{ "correctness", "logic errors, wrong conditions, off-by-one, and unhandled edge cases (empty, zero, negative, boundary values)" },
	{ "security", "input handling: injection, path traversal, unsafe deserialization, unvalidated or unescaped input, auth/permission flaws" },
	{ "concurrency", "shared mutable state, races, locking, ordering, atomicity, deadlocks, and stale caches" },
	{ "data-io", "parsing and serialization, encodings, quoting and escaping, files, streams, and dates, times and time zones" },
	{ "numbers", "rounding, precision, overflow, NaN/Inf, units, integer division, and fixed-point/money arithmetic" },
	{ "contract", "documented or implied API contracts: types, return values, invariants, error paths, and swallowed or misleading errors" },
	{ "resources", "leaks, unbounded growth, needless repeated work, O(n^2) traps, and blocking calls" },
	{ "regressions", "what currently working behaviour a fix could break, missing invariants, and exact checks that prove each fix" },
}

local SOLVE_STRATEGIES = {
	{ "first-principles", "Solve from first principles, deriving every step explicitly without relying on memorized shortcuts." },
	{ "verify", "Solve the problem, then independently verify the result using a completely different method (substitution, dimensional check, or alternate derivation)." },
	{ "backwards", "Work backwards from the required constraints and properties the final answer must satisfy." },
	{ "assumptions", "List every implicit assumption and edge condition first, verify each one, then solve." },
	{ "direct", "Solve cleanly via the most direct rigorous derivation, checking arithmetic/logic at every step." },
	{ "trap", "Actively hunt for subtle traps, ambiguities, wording edge cases, off-by-one errors, or hidden constraints before solving." },
	{ "cases", "Test small cases, boundary values, or concrete enumerations first to uncover the exact pattern and verify the general answer." },
	{ "devil", "Solve the problem, then construct the strongest possible counterargument against your own answer and revise if the counterargument holds." },
}

local IMPLEMENT_ROLES = {
	{ "minimal-patch", "Design the smallest, lowest-risk change that satisfies every requirement without touching unrelated code. Give exact file:line edits." },
	{ "structural-clean", "Design the cleanest modular implementation respecting all architectural boundaries and invariants. Give exact file:line edits." },
	{ "edge-hardened", "Design the implementation focusing specifically on defensive handling of all boundary inputs, errors, and failure modes." },
	{ "perf-aware", "Design the implementation avoiding unnecessary allocations, copies, lock contention, or algorithmic blowups while preserving correctness." },
	{ "interface-contract", "Audit all public/internal APIs, callers, types, and documentation affected by this task; list every contract that must hold." },
	{ "edge-breaker", "Actively try to break candidate implementations: list concrete adversarial inputs, races, and corner cases that naive fixes miss." },
	{ "regression-scout", "Identify existing tests, callers, and subtle behaviours in the repo that edits for this task could accidentally break." },
	{ "test-designer", "Design exact, minimal, high-signal verification commands and regression tests that prove correctness and catch edge cases." },
}

local DEBUG_ROLES = {
	{ "repro-path", "Trace the exact execution path from trigger to failure symptom with concrete file:line citations." },
	{ "state-lifecycle", "Inspect object/resource initialization, mutation, cleanup, and state transitions for illegal or stale states." },
	{ "boundary-inputs", "Check empty, zero, null, max-size, malformed, or unexpected input shapes along the failing path." },
	{ "async-race", "Check concurrency, async ordering, cancellation, timeouts, locks, and signal/event races." },
	{ "error-propagation", "Check swallowed errors, wrong error codes, partial failure rollback, and misleading fallbacks." },
	{ "recent-regressions", "Check git history, recent diffs, and related modules for mismatches or incomplete refactors." },
	{ "config-env", "Check configuration parsing, defaults, environment variables, paths, and platform/toolchain differences." },
	{ "minimal-fix", "Synthesize the narrowest root-cause fix hypothesis and the exact command/test that distinguishes it from symptom-patching." },
}

local REVERSE_ROLES = {
	{ "entry-control-flow", "Map entry points, dispatch tables, call graph, and main control-flow branches with exact symbol/address/line references." },
	{ "data-structures", "Reconstruct key structs, layouts, state containers, ownership, and invariants from observed accesses." },
	{ "protocol-io", "Analyze input/output formats, framing, serialization, IPC, or wire/file schemas." },
	{ "encoding-transforms", "Identify hashing, compression, bit-packing, obfuscation, or mathematical transforms and verify exact parameters." },
	{ "state-machine", "Extract the finite-state transitions, preconditions, and terminal/error states." },
	{ "edge-checks", "Catalog all guards, validation checks, bounds assertions, and hidden/fallback branches." },
	{ "assumptions-audit", "Challenge every tentative interpretation against concrete evidence; flag unverified guesses explicitly." },
	{ "synthesis-map", "Produce a concise, verified architectural map linking components, invariants, and open questions." },
}

local PERF_ROLES = {
	{ "hotspot-profile", "Locate the true critical-path hotspots (kernels, hot loops, serialization, I/O) with concrete file:line evidence." },
	{ "memory-bandwidth", "Analyze memory layout, coalescing, cache locality, KV/buffer footprint, host-device transfers, and bandwidth ceilings." },
	{ "occupancy-registers", "Analyze CUDA block/warp geometry, register pressure, shared memory, tensor-core utilization, and SM89/Ada specifics." },
	{ "sync-graphs", "Analyze stream synchronization, CUDA graph capture/replay overhead, launch latency, and multi-lane batching stalls." },
	{ "cpu-overhead", "Analyze host-side scheduling, tokenization, allocations, locking, and Raptor Lake CPU/SIMD bottlenecks." },
	{ "algorithmic", "Identify asymptotic, redundant-work, fusion, or precomputation opportunities that reduce total work per token/task." },
	{ "numerical-accuracy", "Audit numerical stability, precision (FP32/BF16/FP16/INT8/ternary), rounding, and perplexity/output-distribution invariants." },
	{ "regression-safety", "Check VRAM headroom, memory safety, edge batch sizes (1/4/8 lanes), and exact benchmark/verification criteria." },
}

local MODE_ROLES: { [string]: { { string } } } = {
	review = REVIEW_LENSES,
	solve = SOLVE_STRATEGIES,
	implement = IMPLEMENT_ROLES,
	debug = DEBUG_ROLES,
	reverse = REVERSE_ROLES,
	perf = PERF_ROLES,
}

local MODE_BUDGETS: { [string]: number } = {
	review = 120000,
	solve = 180000,
	implement = 180000,
	debug = 140000,
	reverse = 160000,
	perf = 180000,
	verify = 100000,
}

local COMPLEXITY_MULT: { [string]: number } = {
	low = 0.55,
	medium = 1.0,
	high = 1.35,
}

local DEFAULT_BEST_OF = 1
local MAX_WORKERS = 16

local HIGH_EVIDENCE_STRATEGIES: { [string]: boolean } = {
	verify = true,
	trap = true,
	devil = true,
	cases = true,
	["edge-breaker"] = true,
	["numerical-accuracy"] = true,
}

local function trim(s: string): string
	return (s:gsub("^%s+", ""):gsub("%s+$", ""))
end

local function review_brief(task: string, lens: string, focus: string, n: number, mode: string): string
	return table.concat({
		("You are one of %d parallel %s specialists. Your lens is %s: %s."):format(n, mode, lens, focus),
		"Work read-only: inspect files and run read-only commands if helpful; do NOT edit any file.",
		"You are a worker: do NOT call bonsai-team tools or spawn subagents.",
		"Report ONLY claims backed by direct evidence. For each item use this compact format:",
		"- FINDING [severity=critical|high|medium|low] [location=file:line]: <concise issue>",
		"  EVIDENCE: <exact code/output/counterexample proving it>",
		"  FIX: <smallest concrete change>",
		"If nothing falls under your lens, reply exactly: NONE",
		"Keep total report under 450 words.",
		"",
		"Task:",
		task,
	}, "\n")
end

local function solve_brief(task: string, name: string, strategy: string, n: number): string
	return table.concat({
		("You are one of %d independent solvers working in parallel. Strategy (%s): %s"):format(n, name, strategy),
		"Do NOT edit files and do NOT spawn subagents.",
		"Keep your final reply concise and evidence-backed:",
		"1. Key derivation or counterexample (short, exact).",
		"2. Verification check you performed.",
		"3. Final two lines (exact format):",
		"CONFIDENCE: high|medium|low",
		"ANSWER: <your exact final answer>",
		"",
		"Problem:",
		task,
	}, "\n")
end

local function roles_for(args: any): ({ { name: string, brief: (string, number) -> string } }, string)
	local mode = if type(args.mode) == "string" and MODE_ROLES[args.mode] ~= nil then args.mode else "review"
	local roles = {}
	if type(args.roles) == "table" and #args.roles > 0 then
		for _, role in ipairs(args.roles) do
			local name, focus = tostring(role.name or "role"), tostring(role.focus or "")
			table.insert(roles, {
				name = name,
				brief = function(task, n)
					return review_brief(task, name, focus, n, mode)
				end,
			})
		end
	elseif mode == "solve" then
		for _, entry in ipairs(SOLVE_STRATEGIES) do
			table.insert(roles, {
				name = entry[1],
				brief = function(task, n)
					return solve_brief(task, entry[1], entry[2], n)
				end,
			})
		end
	else
		local list = MODE_ROLES[mode] or REVIEW_LENSES
		for _, entry in ipairs(list) do
			table.insert(roles, {
				name = entry[1],
				brief = function(task, n)
					return review_brief(task, entry[1], entry[2], n, mode)
				end,
			})
		end
	end
	return roles, mode
end

local function running_workers(ctx: any): number
	local ids = ctx.state:get("active_team")
	if type(ids) ~= "table" then
		return 0
	end
	local running = 0
	for _, id in ipairs(ids) do
		local ok, out = pcall(function()
			return swarm:subagent_await({ id = id, wait = false })
		end)
		if ok and type(out) == "table" and out.status == "running" then
			running += 1
		end
	end
	return running
end

local function team(args: any, ctx: any): any
	local running = running_workers(ctx)
	if running > 0 then
		return {
			error = ("%d workers of an active wave are still running. Workers never start nested teams; complete your own lens and report."):format(running),
		}
	end
	local task = args.task
	if type(task) ~= "string" or #task == 0 then
		return { error = "`task` is required: pass the user's task text verbatim." }
	end
	local roles, mode = roles_for(args)
	local copies = math.clamp(tonumber(args.best_of) or DEFAULT_BEST_OF, 1, 2)
	local total = #roles * copies
	if total > MAX_WORKERS then
		return { error = ("%d workers requested; maximum is %d."):format(total, MAX_WORKERS) }
	end
	local base_budget = tonumber(args.budget_tokens) or MODE_BUDGETS[mode] or 160000
	local c_mult = if type(args.complexity) == "string" and COMPLEXITY_MULT[args.complexity] ~= nil
		then COMPLEXITY_MULT[args.complexity]
		else 1.0
	local budget = math.max(8000, math.floor(base_budget * c_mult))
	local workers = {}
	local role_map = {}
	for copy = 1, copies do
		for _, role in ipairs(roles) do
			local label = if copies > 1 then ("%s-%d"):format(role.name, copy) else role.name
			local spawned = swarm:subagent_spawn({
				task = role.brief(task, total),
				persona = label,
				budget_tokens = budget,
			})
			table.insert(workers, { id = spawned.id, role = label })
			role_map[spawned.id] = label
		end
	end
	local ids = {}
	for _, worker in ipairs(workers) do
		table.insert(ids, worker.id)
	end
	ctx.state:set("active_team", ids)
	ctx.state:set("active_roles", role_map)
	ctx.state:set("active_mode", mode)

	local merge_guidance = if mode == "solve"
		then "After all workers finish, call `bonsai-team.synthesize{ids=..., mode=\"solve\"}`. Do NOT blindly follow majority vote: if any minority answer has a counterexample, edge-case catch, or verification proof, verify it directly or call `bonsai-team.verify_claims` to settle the split."
		else "After all workers finish, call `bonsai-team.synthesize{ids=..., mode=\"" .. mode .. "\"}`. Keep corroborated findings AND independently check every high-evidence minority finding (single worker with file:line + proof) before discarding it. Apply edits cleanly and verify with the project's own checks before finishing."

	return {
		mode = mode,
		worker_count = total,
		budget_tokens = budget,
		workers = workers,
		next = "Wait and synthesize in ONE tool call via `bonsai-team.await_and_synthesize{}` (or await individually with swarm.subagent_await then call `bonsai-team.synthesize`). "
			.. merge_guidance,
	}
end

-- Extract the last `ANSWER: ...` line and `CONFIDENCE: ...` line from a worker summary.
local function parse_solve_output(text: string): (string?, string?, boolean)
	local answer: string? = nil
	local confidence: string? = nil
	for line in (text .. "\n"):gmatch("([^\r\n]*)\r?\n") do
		local a = line:match("^%s*ANSWER:%s*(.+)$")
		if a ~= nil then
			answer = trim(a)
		end
		local c = line:match("^%s*CONFIDENCE:%s*(%a+)")
		if c ~= nil then
			confidence = c:lower()
		end
	end
	local lower = text:lower()
	local has_proof = (lower:find("counterexample", 1, true) ~= nil)
		or (lower:find("verif", 1, true) ~= nil)
		or (lower:find("substitut", 1, true) ~= nil)
		or (lower:find("edge case", 1, true) ~= nil)
		or (lower:find("contradict", 1, true) ~= nil)
		or (lower:find("qed", 1, true) ~= nil)
	return answer, confidence, has_proof
end

-- Normalize answers so markdown/LaTeX formatting (`42`, **42**, $42$, \boxed{42}) cluster cleanly.
local function normalize_answer(ans: string): string
	local s = trim(ans)
	local boxed = s:match("\\boxed%{(.-)%}")
	if boxed ~= nil and #boxed > 0 then
		s = boxed
	end
	s = s:gsub("`", ""):gsub("%*%*", ""):gsub("%$", "")
	return trim(s:lower():gsub("%s+", " "):gsub("[%.]+$", ""))
end

-- Bucket file:line locations into 10-line windows so two lenses flagging lines 142 & 146 corroborate.
local function location_bucket_key(loc: string): string
	local file, line_str = loc:match("^(.+):(%d+)")
	if file ~= nil and line_str ~= nil then
		local line_num = tonumber(line_str) or 0
		return ("%s:b%d"):format(file:lower(), math.floor(line_num / 10))
	end
	return loc:lower()
end

-- Extract structured `- FINDING ...` items + compact evidence/fix snippets.
local function parse_findings(text: string, role: string): { { location: string, severity: string, summary: string, has_evidence: boolean, evidence: string, fix: string, role: string } }
	local out = {}
	if trim(text) == "NONE" then
		return out
	end
	local lines = {}
	for line in (text .. "\n"):gmatch("([^\r\n]*)\r?\n") do
		table.insert(lines, line)
	end
	for i, line in ipairs(lines) do
		local sev, loc, desc = line:match("FINDING%s*%[severity=([^%]]+)%]%s*%[location=([^%]]+)%]%s*:%s*(.+)")
		if sev ~= nil and loc ~= nil and desc ~= nil then
			local has_ev = false
			local ev_snippet = ""
			local fix_snippet = ""
			for j = i + 1, math.min(#lines, i + 5) do
				local ev = lines[j]:match("EVIDENCE:%s*(.+)") or lines[j]:match("COUNTEREXAMPLE:%s*(.+)")
				if ev ~= nil then
					has_ev = true
					ev_snippet = trim(ev):sub(1, 220)
				end
				local fx = lines[j]:match("FIX:%s*(.+)")
				if fx ~= nil then
					fix_snippet = trim(fx):sub(1, 220)
				end
			end
			table.insert(out, {
				location = trim(loc),
				severity = trim(sev):lower(),
				summary = trim(desc),
				has_evidence = has_ev,
				evidence = ev_snippet,
				fix = fix_snippet,
				role = role,
			})
		end
	end
	return out
end

local function synthesize(args: any, ctx: any): any
	local ids = args.ids
	if type(ids) ~= "table" or #ids == 0 then
		ids = ctx.state:get("active_team") or {}
	end
	local role_map = ctx.state:get("active_roles") or {}
	local mode = if type(args.mode) == "string" then args.mode else (ctx.state:get("active_mode") or "review")

	local completed = 0
	local failed = 0
	local pending = 0
	local worker_rows = {}

	for _, id in ipairs(ids) do
		local out = swarm:subagent_await({ id = id, wait = false })
		local role = role_map[id] or id
		local status = tostring(out.status or "unknown")
		if status == "running" then
			pending += 1
		elseif status == "completed" or status == "done" or status == "succeeded" then
			completed += 1
		else
			failed += 1
		end
		table.insert(worker_rows, {
			id = id,
			role = role,
			status = status,
			summary = tostring(out.result_summary or ""),
			artifact = out.result_artifact,
		})
	end

	if mode == "solve" then
		local clusters: { [string]: { canonical: string, count: number, roles: { string }, high_conf: number, proof_backed: number, evidence_score: number } } = {}
		local order = {}
		local unparsed = {}
		for _, w in ipairs(worker_rows) do
			local ans, conf, has_proof = parse_solve_output(w.summary)
			if ans ~= nil and #ans > 0 then
				local key = normalize_answer(ans)
				local bucket = clusters[key]
				if bucket == nil then
					bucket = { canonical = ans, count = 0, roles = {}, high_conf = 0, proof_backed = 0, evidence_score = 0 }
					clusters[key] = bucket
					table.insert(order, key)
				end
				bucket.count += 1
				table.insert(bucket.roles, w.role)
				if conf == "high" then
					bucket.high_conf += 1
				end
				if has_proof or HIGH_EVIDENCE_STRATEGIES[w.role] then
					bucket.proof_backed += 1
				end
			else
				table.insert(unparsed, w.role)
			end
		end

		for _, key in ipairs(order) do
			local b = clusters[key]
			b.evidence_score = b.count + 1.5 * b.proof_backed + 0.5 * b.high_conf
		end
		table.sort(order, function(a, b)
			local ca, cb = clusters[a], clusters[b]
			if ca.evidence_score ~= cb.evidence_score then
				return ca.evidence_score > cb.evidence_score
			end
			return ca.count > cb.count
		end)

		local ranked = {}
		local minority_alerts = {}
		local top_count = if #order > 0 then clusters[order[1]].count else 0
		for idx, key in ipairs(order) do
			local b = clusters[key]
			table.insert(ranked, b)
			if idx > 1 and (b.proof_backed > 0 or b.high_conf > 0 or b.count >= math.max(2, math.floor(top_count / 2))) then
				table.insert(minority_alerts, {
					answer = b.canonical,
					count = b.count,
					roles = b.roles,
					reason = "Minority answer backed by verification/counterexample/high-confidence check; DO NOT discard by majority vote alone.",
				})
			end
		end

		local unanimous = (#ranked == 1 and completed >= 2)
		local recommendation = if unanimous
			then "All parsed solvers agree. Spot-check the derivation once, then emit the final answer."
			elseif #minority_alerts > 0
			then "CONTESTED WITH HIGH-EVIDENCE MINORITY: Do NOT trust majority vote blindly. Independently check the minority vs leading answer, or call `bonsai-team.verify_claims` with the candidate answers."
			else "Multiple answers returned. Verify the leading candidates before emitting the final answer."

		return {
			mode = "solve",
			completed = completed,
			pending = pending,
			failed = failed,
			unanimous = unanimous,
			clusters = ranked,
			minority_alerts = minority_alerts,
			unparsed_roles = unparsed,
			recommendation = recommendation,
		}
	end

	if mode == "verify" then
		local verdicts: { [number]: { claim_index: number, falsifier: string, verifier: string, summary_falsifier: string, summary_verifier: string } } = {}
		for _, w in ipairs(worker_rows) do
			local kind, idx_s = w.role:match("^(%a+)%-(%d+)$")
			local idx = tonumber(idx_s) or 1
			if verdicts[idx] == nil then
				verdicts[idx] = { claim_index = idx, falsifier = "UNKNOWN", verifier = "UNKNOWN", summary_falsifier = "", summary_verifier = "" }
			end
			local v = w.summary:match("VERDICT:%s*([A-Z]+)") or "UNKNOWN"
			if kind == "falsify" then
				verdicts[idx].falsifier = v
				verdicts[idx].summary_falsifier = w.summary:sub(1, 280)
			else
				verdicts[idx].verifier = v
				verdicts[idx].summary_verifier = w.summary:sub(1, 280)
			end
		end
		local list = {}
		for _, v in pairs(verdicts) do
			table.insert(list, v)
		end
		table.sort(list, function(a, b) return a.claim_index < b.claim_index end)
		return {
			mode = "verify",
			completed = completed,
			pending = pending,
			failed = failed,
			claim_verdicts = list,
			recommendation = "Prefer claims with falsifier=SURVIVED and verifier=CONFIRMED; discard claims with falsifier=REFUTED.",
		}
	end

	-- Non-solve modes: cluster findings by 10-line location bucket, separating corroborated vs high-evidence minority.
	local by_loc: { [string]: { location: string, count: number, max_severity: string, roles: { string }, summaries: { string }, evidence: { string }, fixes: { string }, evidence_count: number } } = {}
	local loc_order = {}
	local sev_rank: { [string]: number } = { critical = 4, high = 3, medium = 2, low = 1 }
	local unstructured_roles = {}

	for _, w in ipairs(worker_rows) do
		local found = parse_findings(w.summary, w.role)
		if #found == 0 and trim(w.summary) ~= "NONE" and #trim(w.summary) > 0 then
			table.insert(unstructured_roles, w.role)
		end
		for _, f in ipairs(found) do
			local key = location_bucket_key(f.location)
			local bucket = by_loc[key]
			if bucket == nil then
				bucket = {
					location = f.location,
					count = 0,
					max_severity = f.severity,
					roles = {},
					summaries = {},
					evidence = {},
					fixes = {},
					evidence_count = 0,
				}
				by_loc[key] = bucket
				table.insert(loc_order, key)
			end
			bucket.count += 1
			table.insert(bucket.roles, f.role)
			table.insert(bucket.summaries, f.summary)
			if #f.evidence > 0 then
				table.insert(bucket.evidence, f.evidence)
			end
			if #f.fix > 0 then
				table.insert(bucket.fixes, f.fix)
			end
			if f.has_evidence then
				bucket.evidence_count += 1
			end
			if (sev_rank[f.severity] or 0) > (sev_rank[bucket.max_severity] or 0) then
				bucket.max_severity = f.severity
			end
		end
	end

	local corroborated = {}
	local minority_high_evidence = {}
	for _, key in ipairs(loc_order) do
		local b = by_loc[key]
		if b.count >= 2 then
			table.insert(corroborated, b)
		elseif b.evidence_count > 0 or (sev_rank[b.max_severity] or 0) >= 3 then
			table.insert(minority_high_evidence, b)
		end
	end

	return {
		mode = mode,
		completed = completed,
		pending = pending,
		failed = failed,
		corroborated_findings = corroborated,
		minority_high_evidence_findings = minority_high_evidence,
		unstructured_roles = unstructured_roles,
		recommendation = "Verify every corroborated finding AND every minority_high_evidence finding directly in code/tests. Do not drop a single-worker finding that provides concrete evidence.",
	}
end

local function verify_claims(args: any, ctx: any): any
	local running = running_workers(ctx)
	if running > 0 then
		return {
			error = ("%d workers are still running. Wait for them before starting a verification wave."):format(running),
		}
	end
	local task = args.task
	local claims = args.claims
	if type(task) ~= "string" or #task == 0 or type(claims) ~= "table" or #claims == 0 then
		return { error = "`task` and a non-empty `claims` array are required." }
	end
	local max_claims = math.min(#claims, 4) -- 2 adversarial workers (falsifier + verifier) per claim <= 8 workers
	local budget = tonumber(args.budget_tokens) or MODE_BUDGETS.verify
	local workers = {}
	local role_map = {}

	for i = 1, max_claims do
		local claim = tostring(claims[i])
		local falsifier_prompt = table.concat({
			("You are an adversarial FALSIFIER for Claim #%d. Your ONLY job is to find a concrete flaw, counterexample, edge case, or code/math contradiction that DISPROVES this claim."):format(i),
			"Work read-only; do NOT edit files or spawn subagents.",
			"End with one line: VERDICT: REFUTED | SURVIVED",
			"",
			"Claim:",
			claim,
			"",
			"Original Task:",
			task,
		}, "\n")
		local verifier_prompt = table.concat({
			("You are an independent VERIFIER for Claim #%d. Independently check whether this claim holds using a fresh derivation, code inspection, or test check."):format(i),
			"Work read-only; do NOT edit files or spawn subagents.",
			"End with one line: VERDICT: CONFIRMED | UNCONFIRMED",
			"",
			"Claim:",
			claim,
			"",
			"Original Task:",
			task,
		}, "\n")
		local f_spawn = swarm:subagent_spawn({
			task = falsifier_prompt,
			persona = ("falsify-%d"):format(i),
			budget_tokens = budget,
		})
		local v_spawn = swarm:subagent_spawn({
			task = verifier_prompt,
			persona = ("verify-%d"):format(i),
			budget_tokens = budget,
		})
		table.insert(workers, { id = f_spawn.id, role = ("falsify-%d"):format(i), claim_index = i })
		table.insert(workers, { id = v_spawn.id, role = ("verify-%d"):format(i), claim_index = i })
		role_map[f_spawn.id] = ("falsify-%d"):format(i)
		role_map[v_spawn.id] = ("verify-%d"):format(i)
	end

	local ids = {}
	for _, w in ipairs(workers) do
		table.insert(ids, w.id)
	end
	ctx.state:set("active_team", ids)
	ctx.state:set("active_roles", role_map)
	ctx.state:set("active_mode", "verify")

	return {
		workers = workers,
		next = "Wait for all verification workers in ONE turn with swarm.subagent_await (timeout_ms = 900000). Prefer the claim whose falsifier failed to break it AND whose verifier confirmed it with concrete evidence.",
	}
end

local function await_and_synthesize(args: any, ctx: any): any
	local ids = args.ids
	if type(ids) ~= "table" or #ids == 0 then
		ids = ctx.state:get("active_team") or {}
	end
	local timeout_ms = tonumber(args.timeout_ms) or 900000
	for _, id in ipairs(ids) do
		pcall(function()
			swarm:subagent_await({ id = id, wait = true, timeout_ms = timeout_ms })
		end)
	end
	return synthesize({ ids = ids, mode = args.mode }, ctx)
end

local function collect(args: any, ctx: any): any
	local rows = {}
	local ids = args.ids
	if type(ids) ~= "table" or #ids == 0 then
		ids = ctx.state:get("active_team") or {}
	end
	for _, id in ipairs(ids) do
		local out = swarm:subagent_await({ id = id, wait = false })
		table.insert(rows, {
			id = id,
			status = out.status,
			summary = out.result_summary,
			artifact = out.result_artifact,
		})
	end
	return { workers = rows }
end

return {
	name = "bonsai-team",
	version = "0.3.0",
	api = 1,
	description = "Deterministic 8-worker collective-intelligence fan-out, evidence-weighted synthesis with minority preservation, single-call await_and_synthesize, and adversarial disagreement verification for Bonsai models.",
	models = { "*bonsai*" },
	permissions = { "swarm_spawn", "swarm_message", "workspace_read", "git_read", "state_read", "state_write" },
	tools = {
		team = {
			summary = "Spawn 8 specialized parallel Bonsai workers (review, solve, implement, debug, reverse, perf)",
			description = "Call this first for any non-trivial task. Spawns 8 parallel workers deterministically in code "
				.. "(no planning turn needed). Modes: `review` (8 audit lenses), `solve` (8 diverse reasoning strategies), "
				.. "`implement` (4 competing patch designs + 4 adversarial/contract/test auditors), `debug` (8 root-cause lenses), "
				.. "`reverse` (8 authorized reverse-engineering lenses), `perf` (8 CUDA/systems/numerical lenses). "
				.. "Pass `task` verbatim and optional `complexity` (low|medium|high). Then call `await_and_synthesize{}`.",
			parameters = {
				type = "object",
				properties = {
					task = { type = "string", description = "The user's task, verbatim." },
					mode = { type = "string", enum = { "review", "solve", "implement", "debug", "reverse", "perf" } },
					complexity = { type = "string", enum = { "low", "medium", "high" } },
					roles = {
						type = "array",
						items = {
							type = "object",
							properties = { name = { type = "string" }, focus = { type = "string" } },
							required = { "name", "focus" },
						},
					},
					best_of = { type = "integer", minimum = 1, maximum = 2 },
					budget_tokens = { type = "integer", minimum = 1000 },
				},
				required = { "task" },
			},
			run = team,
		},
		await_and_synthesize = {
			summary = "Wait for all active team workers and run deterministic evidence-weighted synthesis in ONE tool call",
			description = "Blocks until all active workers finish (default timeout 900s), then runs `synthesize` to cluster "
				.. "answers/findings, rank by evidence_score (not raw majority vote), and surface minority alerts or verification verdicts.",
			parameters = {
				type = "object",
				properties = {
					ids = { type = "array", items = { type = "string" } },
					mode = { type = "string", enum = { "review", "solve", "implement", "debug", "reverse", "perf", "verify" } },
					timeout_ms = { type = "integer", minimum = 1000 },
				},
			},
			run = await_and_synthesize,
		},
		synthesize = {
			summary = "Deterministically cluster worker results and flag high-evidence minority solutions",
			description = "Reads finished worker summaries in code, clusters answers/findings by normalized answer or 10-line "
				.. "location bucket, ranks by evidence_score, and surfaces high-evidence minority solutions and counterexamples.",
			parameters = {
				type = "object",
				properties = {
					ids = { type = "array", items = { type = "string" } },
					mode = { type = "string", enum = { "review", "solve", "implement", "debug", "reverse", "perf", "verify" } },
				},
			},
			run = synthesize,
		},
		verify_claims = {
			summary = "Dispatch paired adversarial falsifier + independent verifier workers on contested claims",
			description = "Given up to 4 contested candidate answers or high-risk minority findings, spawns 2 workers "
				.. "per claim (1 falsifier trying to disprove it + 1 independent verifier) in parallel (up to 8 workers).",
			parameters = {
				type = "object",
				properties = {
					task = { type = "string", description = "Original task text." },
					claims = { type = "array", items = { type = "string" }, minItems = 1, maxItems = 4 },
					budget_tokens = { type = "integer", minimum = 1000 },
				},
				required = { "task", "claims" },
			},
			run = verify_claims,
		},
		collect = {
			summary = "Read raw status and results of team workers without waiting",
			description = "Non-blocking: returns each worker's status, summary, and artifact reference.",
			parameters = {
				type = "object",
				properties = { ids = { type = "array", items = { type = "string" } } },
			},
			run = collect,
		},
	},
	docs = {
		{
			id = "bonsai-team",
			title = "bonsai-team plugin v0.2.0",
			body = "8-worker collective-intelligence fan-out for Bonsai models. Use `bonsai-team.team{task, mode}` "
				.. "(modes: review, solve, implement, debug, reverse, perf), wait with `swarm.subagent_await`, "
				.. "aggregate with `bonsai-team.synthesize{ids, mode}` (preserves high-evidence minority solutions), "
				.. "and resolve splits with `bonsai-team.verify_claims{task, claims}`.",
		},
	},
}
