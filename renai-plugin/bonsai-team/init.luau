--!strict
-- bonsai-team: a fixed fan-out of Bonsai workers, decided by code rather than by the model.
--
-- Measured on this machine (the-bonsai-team README, audit benchmark): a Bonsai orchestrator
-- that plans its own delegation sends out 3 workers where 6-8 help, and spends 15-25K
-- thinking tokens per planning turn deciding who does what. This plugin takes that decision
-- away: `team` spawns a fixed, general set of roles at once and returns their ids, so the
-- orchestrator's only jobs are to wait and to merge.
--
-- Plugin tools have a 5-second wall limit, so `team` never waits for a worker: the
-- orchestrator waits with the native `swarm.subagent_await` (up to 15 minutes per call), and
-- `collect` is a non-blocking status read.
--
-- Nothing here names a task, a file, an identifier or an expected answer (renai AGENTS.md
-- §27.2): the lenses are standard review categories and the solve strategies are standard
-- problem-solving checks.

local REVIEW_LENSES = {
	{ "correctness", "logic errors, wrong conditions, off-by-one, and unhandled edge cases (empty, zero, negative, boundary values)" },
	{ "security", "input handling: injection, path traversal, unsafe deserialization, unvalidated or unescaped input" },
	{ "concurrency", "shared mutable state, races, locking, atomicity, and stale caches" },
	{ "data-io", "parsing and serialization, encodings, quoting and escaping, files, and dates, times and time zones" },
	{ "numbers", "rounding, precision, overflow, units, and money arithmetic" },
	{ "contract", "the documented or implied contract: types, return values, error paths, and swallowed or misleading errors" },
	{ "resources", "leaks, unbounded growth, needless repeated work, and blocking calls" },
	{ "regressions", "what currently working behaviour a fix could break, and which checks would prove each fix" },
}

local SOLVE_STRATEGIES = {
	{ "first-principles", "Solve it from first principles." },
	{ "verify", "Solve it, then verify the result by an independent method (substitution, an estimate, or a different derivation)." },
	{ "backwards", "Solve it by working backwards from what the answer must satisfy." },
	{ "assumptions", "Solve it while listing every assumption explicitly and checking each one." },
	{ "direct", "Solve it the most direct way you can." },
	{ "trap", "Solve it while actively looking for a trap, an ambiguity or a misreading in the question." },
	{ "cases", "Solve it by trying small cases or enumerating possibilities first." },
	{ "devil", "Solve it, then argue against your own answer and revise it if the argument holds." },
}

local DEFAULT_BUDGET = 200000
-- Copies of every role when the caller does not say. 1 until best-of-2 is measured (the
-- overnight benchmark runs a copy of this file with 2 as its own arm).
local DEFAULT_BEST_OF = 1
local MAX_WORKERS = 16

local function review_brief(task: string, lens: string, focus: string, n: number): string
	return table.concat({
		("You are one of %d reviewers working on the same task in parallel. Your lens is %s: %s."):format(n, lens, focus),
		"Work read-only: read the code and run read-only commands if they help; do not edit any file.",
		"You are a worker: do not start a team of your own.",
		"Report only what you can point to. For each finding give the location (file:line), what is wrong, the evidence, and the smallest fix. If nothing falls under your lens, reply NONE.",
		"Keep the report under 400 words.",
		"",
		"Task:",
		task,
	}, "\n")
end

local function solve_brief(task: string, strategy: string, n: number): string
	return table.concat({
		("You are one of %d solvers working on the same problem independently. %s"):format(n, strategy),
		"Do not edit any file, and do not start a team of your own. Keep the reasoning you report short.",
		"End your reply with one line: ANSWER: <your final answer>",
		"",
		"Problem:",
		task,
	}, "\n")
end

-- The roles for one call: the mode's fixed set, or the caller's own.
local function roles_for(args: any): { { name: string, brief: (string, number) -> string } }
	local roles = {}
	if type(args.roles) == "table" and #args.roles > 0 then
		for _, role in ipairs(args.roles) do
			local name, focus = tostring(role.name or "role"), tostring(role.focus or "")
			table.insert(roles, {
				name = name,
				brief = function(task, n)
					return review_brief(task, name, focus, n)
				end,
			})
		end
	elseif args.mode == "solve" then
		for _, entry in ipairs(SOLVE_STRATEGIES) do
			table.insert(roles, {
				name = entry[1],
				brief = function(task, n)
					return solve_brief(task, entry[2], n)
				end,
			})
		end
	else
		for _, entry in ipairs(REVIEW_LENSES) do
			table.insert(roles, {
				name = entry[1],
				brief = function(task, n)
					return review_brief(task, entry[1], entry[2], n)
				end,
			})
		end
	end
	return roles
end

-- How many workers of the last team this plugin started are still running.
--
-- Workers share their parent's registry, so they are offered `team` too, and a tool's
-- context does not say who is calling. A worker that started its own team would fan out
-- recursively (renai sets no depth cap by default), so a team is refused while the
-- previous one is still at work: only the orchestrator, after its team finished, starts
-- another. An id the scheduler no longer knows (a restarted process) counts as finished.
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
			error = ("%d workers of a team are still running. A worker never starts its own team: do your part of the task and report it."):format(running),
		}
	end
	local task = args.task
	if type(task) ~= "string" or #task == 0 then
		return { error = "`task` is required: pass the user's task text verbatim" }
	end
	local roles = roles_for(args)
	local copies = math.clamp(tonumber(args.best_of) or DEFAULT_BEST_OF, 1, 2)
	local total = #roles * copies
	if total > MAX_WORKERS then
		return { error = ("%d workers requested; at most %d"):format(total, MAX_WORKERS) }
	end
	local budget = tonumber(args.budget_tokens) or DEFAULT_BUDGET
	local workers = {}
	for copy = 1, copies do
		for _, role in ipairs(roles) do
			local label = if copies > 1 then ("%s-%d"):format(role.name, copy) else role.name
			local spawned = swarm:subagent_spawn({
				task = role.brief(task, total),
				persona = label,
				budget_tokens = budget,
			})
			table.insert(workers, { id = spawned.id, role = label })
		end
	end
	local ids = {}
	for _, worker in ipairs(workers) do
		table.insert(ids, worker.id)
	end
	ctx.state:set("active_team", ids)
	local merge = if args.mode == "solve"
		then "Take the answer most workers reach unless you can show it wrong; when they split, check the leading answers yourself."
		else "Keep a finding when two or more workers report it or when you can confirm it in the code yourself; drop the rest."
	return {
		workers = workers,
		next = "Wait for every worker now: call swarm.subagent_await once per id, all in this one turn, with timeout_ms = 900000. "
			.. "Then merge. "
			.. merge
			.. " Apply any change yourself, then verify it with the project's own check before you finish.",
	}
end

local function collect(args: any, ctx: any): any
	local rows = {}
	for _, id in ipairs(args.ids or {}) do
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
	version = "0.1.0",
	api = 1,
	description = "A fixed fan-out of parallel Bonsai workers: the code decides the split, the model merges.",
	models = { "*bonsai*" },
	-- A worker runs under its spawner's permissions, so the read grants are what let the
	-- workers read the code. Nothing here writes: workers are told not to edit.
	-- state_read/state_write hold the running team for the recursion guard; a plugin's own
	-- namespaced state is granted without approval, but only when requested.
	permissions = { "swarm_spawn", "swarm_message", "workspace_read", "git_read", "state_read", "state_write" },
	tools = {
		team = {
			summary = "Start a team of parallel workers on the task at once (review lenses, or independent solvers)",
			description = "Call this first for any task worth more than one look: a code review or bug hunt "
				.. "(mode = \"review\", the default: 8 fixed review lenses) or a question with one answer "
				.. "(mode = \"solve\": 8 independent solving strategies). Pass the user's task verbatim as `task`; "
				.. "do not plan the split yourself, the roles are fixed. Returns worker ids at once; then wait "
				.. "for all of them with swarm.subagent_await in one turn and merge. `roles` replaces the fixed "
				.. "set with your own [{name, focus}]; `best_of = 2` runs every role twice. Only the orchestrator "
				.. "calls this: a worker of a team never starts another.",
			parameters = {
				type = "object",
				properties = {
					task = { type = "string", description = "The user's task, verbatim." },
					mode = { type = "string", enum = { "review", "solve" } },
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
		collect = {
			summary = "Read the status and results of team workers without waiting",
			description = "Non-blocking: returns each worker's status and, once finished, its summary or the "
				.. "artifact that holds it. Use swarm.subagent_await to wait.",
			parameters = {
				type = "object",
				properties = { ids = { type = "array", items = { type = "string" } } },
				required = { "ids" },
			},
			run = collect,
		},
	},
	docs = {
		{
			id = "bonsai-team",
			title = "bonsai-team plugin",
			body = "Fixed fan-out for Bonsai models. `bonsai-team.team{task, mode}` spawns 8 workers "
				.. "(review lenses or solve strategies) and returns their ids; wait with "
				.. "`swarm.subagent_await`, merge, apply, verify. Loaded only for models matching *bonsai*.",
		},
	},
}
