-- metalscope for Maki: oMLX's models in /model, the picked one started, /scope, and a live trace panel.
--
-- `metalscope maki install` (maki_install.py) writes this into ~/.config/maki/lua, the model snapshot into
-- ~/.metalscope/maki.json, and Maki's saved model to the installed one. /model lists the snapshot's models as
-- metalscope-omlx/<id>; picking one runs `metalscope omlx <id>`, which loads it. /scope start, stop and check the
-- backend by hand. /scope view (or <C-\>) opens a panel that follows the reply Maki is writing: each token's
-- probability, the top alternatives, the experts it used, and the deepest lens read. It reads metalscope's
-- /scope/api/live stream through curl, so the tokens arrive as the server produces them.

local CONFIG_PATH = maki.fs.normalize("~/.metalscope/maki.json")
local SETTINGS_PATH = maki.fs.normalize("~/.omlx/settings.json")
local SLUG = "metalscope-omlx"
local CLIENT = "maki"
local PANEL_ROWS = 12
local TEXT_ROWS = 6

local function decode(text)
  if not text then return nil end
  local ok, value = pcall(maki.json.decode, text)
  return ok and type(value) == "table" and value or nil
end

local cfg = decode(maki.fs.read(CONFIG_PATH)) or {}
local omlx = cfg.omlx or {}
local command = (type(cfg.command) == "string" and cfg.command ~= "") and cfg.command or "metalscope"
local default_model = type(cfg.default_model) == "string" and cfg.default_model or nil
local base_url = type(omlx.base_url) == "string" and omlx.base_url or "http://127.0.0.1:8000"
base_url = base_url:gsub("/+$", "")

local function argv(extra)
  local out = { command }
  for _, word in ipairs(extra or {}) do out[#out + 1] = word end
  return out
end

local function flash(text)
  maki.ui.flash(text)
end

local function run(extra, on_exit)
  local id, err = maki.fn.jobstart(argv(extra), { on_exit = on_exit })
  if not id then flash("metalscope could not run: " .. tostring(err)) end
  return id
end

-- oMLX's key, where oMLX keeps it. Read on each request, so a key changed in oMLX.app is picked up.
local function omlx_key()
  local settings = decode(maki.fs.read(SETTINGS_PATH))
  local auth = settings and settings.auth
  return type(auth) == "table" and type(auth.api_key) == "string" and auth.api_key or ""
end

-- oMLX's Qwen chat template reads `enable_thinking` from chat_template_kwargs, as metalscope's status reports.
local function thinking(on)
  return { chat_template_kwargs = { enable_thinking = on } }
end

local rows = {}
for _, model in ipairs(omlx.models or {}) do
  if type(model.id) == "string" and model.id ~= "" then
    local row = { prefixes = { model.id }, tier = "strong" }
    if model.ctx then row.context_window = model.ctx end
    if model.reasoning then
      row.supports_thinking = true
      row.thinking_fields = {
        off = thinking(false), adaptive = thinking(true), minimal = thinking(true),
        low = thinking(true), medium = thinking(true), high = thinking(true),
        xhigh = thinking(true), max = thinking(true),
      }
    end
    if model.vision then row.supports_vision = true end
    rows[#rows + 1] = row
  end
end

maki.provider.register({
  slug = SLUG,
  display_name = "metalscope (oMLX)",
  codec = "openai",
  base_url = base_url .. "/v1",
  family = "generic",
  models = rows,
  auth = function()
    -- Trace this client's requests on demand and let /scope/api/live follow only them.
    local headers = { ["x-scope-trace"] = "1", ["x-scope-trace-client"] = CLIENT }
    local key = omlx_key()
    if key ~= "" then headers.authorization = "Bearer " .. key end
    return { headers = headers }
  end,
})

local function current_model()
  local model = maki.model.get()
  if model and model.provider == SLUG then return model.id end
  return nil
end

local last_started

local function start_model(name, force)
  if not name or name == "" then
    flash("metalscope: name a model: /scope start MODEL")
    return
  end
  local current = maki.model.get()
  if not force and current and current.spec == SLUG .. "/" .. name then
    flash("metalscope: " .. name .. " is already the session model")
    return
  end
  flash("metalscope: starting " .. name .. " (this can take minutes)")
  run({ "omlx", name }, function(_, code)
    if code == 0 then
      last_started = name
      maki.model.set(SLUG .. "/" .. name)
      flash("metalscope: " .. name .. " is ready")
    else
      flash("metalscope: could not start " .. name .. " (exit " .. tostring(code) .. ")")
    end
  end)
end

-- -- the live trace panel ---------------------------------------------------------------------------------------------

local live = { enabled = false, job = nil, tokens = {}, model = nil, done = false, started = nil, dirty = false,
               looping = false, prefill = nil }
local panel = { buf = nil, win = nil }

local function probability_color(p)
  if type(p) ~= "number" then return nil end
  if p >= 0.8 then return "#7ec699" end
  if p >= 0.5 then return "#e5c07b" end
  return "#e06c75"
end

local function push_span(lines, cur, used, text, style, cols)
  local width = maki.ui.display_width(text)
  if used > 0 and used + width > cols then
    lines[#lines + 1] = cur
    cur, used = {}, 0
  end
  if width > cols then
    text = maki.ui.truncate_text(text, cols)
    width = maki.ui.display_width(text)
  end
  cur[#cur + 1] = { text, style }
  return cur, used + width
end

local function split_newlines(text)
  local pieces = {}
  for piece in (text .. "\n"):gmatch("(.-)\n") do pieces[#pieces + 1] = piece end
  if #pieces > 0 and pieces[#pieces] == "" then table.remove(pieces) end
  return pieces
end

local function text_lines(cols, keep)
  local lines, cur, used = {}, {}, 0
  local function flush()
    lines[#lines + 1] = (#cur > 0) and cur or ""
    cur, used = {}, 0
  end
  for _, token in ipairs(live.tokens) do
    local color = probability_color(token.p)
    local style = color and { fg = color } or "status_dim"
    local pieces = split_newlines(token.text or "")
    for k, piece in ipairs(pieces) do
      if k > 1 then flush() end
      if piece ~= "" then cur, used = push_span(lines, cur, used, piece, style, cols) end
    end
  end
  if #cur > 0 then flush() end
  local from = math.max(1, #lines - (keep or TEXT_ROWS) + 1)
  local tail = {}
  for i = from, #lines do tail[#tail + 1] = lines[i] end
  return tail
end

local function alternatives_line(token, cols)
  if not token or type(token.alts) ~= "table" or #token.alts == 0 then return nil end
  local parts = { { "alts ", "dim" } }
  for i = 1, math.min(5, #token.alts) do
    local alt = token.alts[i]
    parts[#parts + 1] = { string.format("%s %.2f", tostring(alt[1]), tonumber(alt[2]) or 0), "status_dim" }
    if i < math.min(5, #token.alts) then parts[#parts + 1] = { "  ", "dim" } end
  end
  return parts
end

local function experts_line(token)
  local k = token and token.expert_k or 0
  if not token or type(token.experts) ~= "table" or k == 0 then return nil end
  local best = {}
  for i, id in ipairs(token.experts) do
    local layer = math.floor((i - 1) / k)
    local weight = (token.expert_w and token.expert_w[i]) or 0
    if not best[layer] or weight > best[layer].w then best[layer] = { id = id, w = weight } end
  end
  local list = {}
  for layer, e in pairs(best) do list[#list + 1] = { layer = layer, id = e.id, w = e.w } end
  table.sort(list, function(a, b) return a.w > b.w end)
  local parts = { { "experts ", "dim" } }
  for i = 1, math.min(4, #list) do
    parts[#parts + 1] = { string.format("L%d:e%d %.2f", list[i].layer, list[i].id, list[i].w / 255), "status_dim" }
    if i < math.min(4, #list) then parts[#parts + 1] = { "  ", "dim" } end
  end
  return parts
end

local function lens_line(token)
  local lens = token and token.lens
  if type(lens) ~= "table" or #lens == 0 then return nil end
  local deep = lens[#lens]
  return { { "lens ", "dim" }, { string.format("L%s %s", tostring(deep[1]), tostring(deep[3])), "status_dim" } }
end

local function header_line()
  local n = #live.tokens
  local last = live.tokens[n]
  local seconds = math.max(1, os.time() - (live.started or os.time()))
  local parts = { { live.model or "metalscope", "bold" } }
  parts[#parts + 1] = { string.format("  %d tok · %.1f tok/s", n, n / seconds), "status_dim" }
  if last and type(last.p) == "number" then
    parts[#parts + 1] = { string.format(" · p %.2f", last.p), { fg = probability_color(last.p) } }
  end
  if live.prefill then parts[#parts + 1] = { string.format(" · prompt %d", live.prefill), "dim" } end
  if live.done then parts[#parts + 1] = { " · done", "dim" } end
  return parts
end

local function update_segment()
  if not live.enabled then return end
  local n = #live.tokens
  local last = live.tokens[n]
  local text = n > 0 and string.format("scope %d tok · p %.2f", n, last.p or 0) or "scope waiting"
  pcall(maki.ui.status_segment, { id = "scope-live", text = text })
end

local function render()
  if not live.enabled then return end
  update_segment()
  if not panel.buf or not panel.win or not panel.win:is_open() then return end
  local size = maki.ui.terminal_size() or {}
  local cols = math.max(20, (size.cols or 80) - 2)
  local lines = { header_line() }
  local body = text_lines(cols)
  if #body == 0 then
    lines[#lines + 1] = { { live.enabled and "waiting for a traced reply (/scope on enables tracing)" or "", "dim" } }
  end
  for _, line in ipairs(body) do lines[#lines + 1] = line end
  local last = live.tokens[#live.tokens]
  local alts = alternatives_line(last, cols)
  if alts then lines[#lines + 1] = alts end
  local experts = experts_line(last)
  if experts then lines[#lines + 1] = experts end
  local lens = lens_line(last)
  if lens then lines[#lines + 1] = lens end
  panel.buf:set_lines(lines)
end

local function ensure_loop()
  if live.looping then return end
  live.looping = true
  maki.async.spawn(function()
    while live.enabled do
      if live.dirty then
        live.dirty = false
        render()
      end
      maki.async.sleep(100)
    end
    live.looping = false
  end)
end

local function open_panel()
  if panel.win and panel.win:is_open() then
    panel.win:show()
    return
  end
  panel.buf = panel.buf or maki.ui.buf()
  panel.win = maki.ui.open_win(panel.buf, {
    split = "below", height = PANEL_ROWS, focus = false, title = "metalscope",
    footer = { { "<C-\\>", "close" } },
  })
end

local function close_panel()
  if panel.win then
    pcall(function() panel.win:close() end)
    panel.win = nil
  end
  pcall(maki.ui.status_segment, { id = "scope-live", remove = true })
end

local function on_event(ev)
  if ev.type == "start" then
    live.tokens = {}
    live.model = ev.model
    live.done = false
    live.started = os.time()
    live.prefill = nil
    live.dirty = true
  elseif ev.type == "prefill" then
    live.prefill = ev.read
    live.dirty = true
  elseif ev.type == "token" then
    if #live.tokens < 2048 then live.tokens[#live.tokens + 1] = ev end
    live.done = false
    live.dirty = true
  elseif ev.type == "end" then
    live.done = true
    live.dirty = true
  elseif ev.type == "capped" then
    live.done = true
    live.dirty = true
  end
end

local function stop_live()
  if live.job then
    pcall(maki.fn.jobstop, live.job)
    live.job = nil
  end
end

local function start_live()
  if live.job or live.starting or not live.enabled then return end
  if not maki.fn.executable("curl") then
    flash("metalscope: curl is not on PATH")
    live.enabled = false
    return
  end
  local cmd = { "curl", "-sN" }
  local key = omlx_key()
  if key ~= "" then
    cmd[#cmd + 1] = "-H"
    cmd[#cmd + 1] = "Authorization: Bearer " .. key
  end
  cmd[#cmd + 1] = base_url .. "/scope/api/live?client=" .. CLIENT .. "&experts=1&lens=1&writes=1"
  live.starting = true
  -- The job belongs to this task, which outlives the /scope command; it stays until the view is off.
  maki.async.spawn(function()
    local id, err = maki.fn.jobstart(cmd, {
      scope = "plugin",                                -- when the host honours it; this task is the fallback
      on_stdout = function(_, line)
        if type(line) ~= "string" then return end
        local payload = line:match("^data:%s*(.+)$")
        if not payload then return end
        local ev = decode(payload)
        if ev then on_event(ev) end
      end,
      on_exit = function()
        live.job = nil
        if live.enabled then
          maki.async.spawn(function()
            maki.async.sleep(2000)
            if live.enabled then start_live() end
          end)
        end
      end,
    })
    live.starting = false
    if not id then
      flash("metalscope live: " .. tostring(err))
      return
    end
    live.job = id
    while live.enabled and live.job == id do
      maki.async.sleep(500)
    end
    if live.job == id then
      pcall(maki.fn.jobstop, id)
      live.job = nil
    end
  end)
end

local function toggle_view()
  live.enabled = not live.enabled
  if live.enabled then
    open_panel()
    start_live()
    ensure_loop()
    live.dirty = true
  else
    stop_live()
    close_panel()
  end
end

-- -- the full board ------------------------------------------------------------------------------------------------

local PAGE_NAMES = { "TOKENS", "MAP", "LENS", "EXPERTS", "RESIDUAL" }
local board = { win = nil, buf = nil, page = 1, focus = nil, compact = false }

local function focus_index()
  local n = #live.tokens
  if n == 0 then return nil end
  return math.max(1, math.min(n, board.focus or n))
end

local function focus_token()
  local i = focus_index()
  return i and live.tokens[i] or nil, i
end

local function board_header()
  local n = #live.tokens
  local i = focus_index()
  local seconds = math.max(1, os.time() - (live.started or os.time()))
  local parts = { { board.compact and "TOKENS (mini)" or (PAGE_NAMES[board.page] or "TOKENS"), "bold" } }
  parts[#parts + 1] = { string.format("  %s · %d tok · %.1f tok/s", live.model or "metalscope", n, n / seconds),
                        "status_dim" }
  if i then parts[#parts + 1] = { string.format(" · token %d/%d", i, n), "dim" } end
  if live.done then parts[#parts + 1] = { " · done", "dim" } end
  return parts
end

local function map_lines(cols, rows)
  local cells, lines, cur, used = {}, {}, {}, 0
  for _, token in ipairs(live.tokens) do
    local color = probability_color(token.p) or "#888888"
    local text = (token.text or ""):gsub("\n", "⏎")
    if text == "" then text = "·" end
    cells[#cells + 1] = { text, { fg = color } }
  end
  for _, cell in ipairs(cells) do
    local width = maki.ui.display_width(cell[1])
    if used + width > cols and #cur > 0 then
      lines[#lines + 1] = cur
      cur, used = {}, 0
    end
    cur[#cur + 1] = cell
    used = used + width
  end
  if #cur > 0 then lines[#lines + 1] = cur end
  local from = math.max(1, #lines - rows + 1)
  local tail = {}
  for i = from, #lines do tail[#tail + 1] = lines[i] end
  return tail
end

local function settling_layer(token)
  local lens = token and token.lens10
  if type(lens) ~= "table" or type(lens.l) ~= "table" or (lens.k or 0) == 0 then return nil end
  local found
  for row, layer in ipairs(lens.l) do
    local cell = lens.c and lens.c[(row - 1) * lens.k + 1]
    local word = cell and lens.w and lens.w[cell + 1]
    if word == token.text then found = layer end
  end
  return found
end

local function lens_lines(cols, rows)
  local token = focus_token()
  local lens = token and token.lens10
  if type(lens) ~= "table" or type(lens.l) ~= "table" then
    return { { "no lens10 yet (the next traced token carries it)", "dim" } }
  end
  local lines = {}
  local settling = { { "SETTLING  ", "bold" } }
  for i = math.max(1, #live.tokens - 4), #live.tokens do
    local t = live.tokens[i]
    local layer = settling_layer(t)
    local text = (t.text or ""):gsub("\n", " ")
    if #text > 8 then text = maki.ui.truncate_text(text, 8) end
    settling[#settling + 1] = { text .. "→" .. (layer and ("L" .. layer) or "?"), "status_dim" }
    settling[#settling + 1] = { "  ", "dim" }
  end
  lines[#lines + 1] = settling
  local k = lens.k or 0
  local per = math.min(k, 3)
  for row, layer in ipairs(lens.l) do
    local parts = { { string.format("L%-3d ", layer), "dim" } }
    for rank = 1, per do
      local idx = (row - 1) * k + rank
      local cell = lens.c and lens.c[idx]
      local word = cell and lens.w and lens.w[cell + 1] or ""
      local p = lens.p and lens.p[idx]
      local prob = (p and p < 255) and math.exp(-p / 20) or nil
      parts[#parts + 1] = { string.format("%s%s  ", word, prob and string.format("(%.2f)", prob) or ""), "status_dim" }
    end
    lines[#lines + 1] = parts
    if #lines >= rows then break end
  end
  return lines
end

local function experts_lines(rows)
  local token = focus_token()
  local k = token and token.expert_k or 0
  if not token or type(token.experts) ~= "table" or k == 0 then
    return { { "no experts for this token (not a MoE forward, or the next token carries them)", "dim" } }
  end
  local lines = {}
  local layers = math.floor(#token.experts / k)
  for layer = 0, layers - 1 do
    local parts = { { string.format("L%-3d ", layer), "dim" } }
    for j = 1, k do
      local i = layer * k + j
      local weight = (token.expert_w and token.expert_w[i]) or 0
      parts[#parts + 1] = { string.format("e%d %.2f  ", token.experts[i], weight / 255), "status_dim" }
    end
    lines[#lines + 1] = parts
    if #lines >= rows then break end
  end
  return lines
end

local function residual_lines(cols, rows)
  local token = focus_token()
  if not token or type(token.writes) ~= "table" or #token.writes == 0 then
    return { { "no residual writes for this token", "dim" } }
  end
  local hc = token.write_k or 1
  local layers = math.floor(#token.writes / hc)
  local maxw = 0
  for i = 1, #token.writes do
    if token.writes[i] > maxw then maxw = token.writes[i] end
  end
  local bar_cols = math.max(4, cols - 20)
  local lines = {}
  for layer = 0, layers - 1 do
    local total = 0
    for j = 1, hc do total = total + (token.writes[layer * hc + j] or 0) end
    local width = math.floor((total / math.max(maxw, 1)) * bar_cols)
    local parts = { { string.format("L%-3d ", layer), "dim" },
                    { string.rep("█", math.max(0, width)), { fg = "#61afef" } },
                    { string.format(" %.2f", total), "status_dim" } }
    if token.reads and (token.read_k or 0) > 0 then
      local best, which = 0, 0
      for j = 1, token.read_k do
        local v = token.reads[layer * token.read_k + j] or 0
        if v > best then best, which = v, j end
      end
      parts[#parts + 1] = { string.format("  read s%d %.2f", which - 1, best), "dim" }
    end
    lines[#lines + 1] = parts
    if #lines >= rows then break end
  end
  return lines
end

local function render_board()
  if not board.win or not board.win:is_open() then return end
  local size = maki.ui.terminal_size() or {}
  local cols = math.max(24, (size.cols or 120) - 2)
  local rows = math.max(6, (size.rows or 40) - 3)
  local lines = { board_header() }
  local page = board.compact and 1 or board.page
  local body
  if page == 1 then
    body = text_lines(cols, math.max(2, rows - 8))
    local token = focus_token()
    local alts = alternatives_line(token, cols)
    if alts then body[#body + 1] = alts end
    local experts = experts_line(token)
    if experts then body[#body + 1] = experts end
    local lens = lens_line(token)
    if lens then body[#body + 1] = lens end
  elseif page == 2 then
    body = map_lines(cols, rows - 2)
  elseif page == 3 then
    body = lens_lines(cols, rows - 1)
  elseif page == 4 then
    body = experts_lines(rows - 1)
  else
    body = residual_lines(cols, rows - 1)
  end
  for _, line in ipairs(body) do lines[#lines + 1] = line end
  if #lines > rows then
    local trimmed = {}
    for i = 1, rows do trimmed[i] = lines[i] end
    lines = trimmed
  end
  board.buf:set_lines(lines)
  update_segment()
end

local function board_key(key)
  if key == "q" or key == "<Esc>" then return true end
  if key == "1" or key == "2" or key == "3" or key == "4" or key == "5" then
    board.page = tonumber(key)
  elseif key == "<Tab>" then
    board.page = board.page % #PAGE_NAMES + 1
  elseif key == "m" then
    board.compact = not board.compact
  elseif key == "h" or key == "l" then
    local n = #live.tokens
    if n > 0 then
      local current = board.focus or n
      board.focus = math.max(1, math.min(n, current + (key == "h" and -1 or 1)))
    end
  end
  live.dirty = true
  return false
end

local function board_loop()
  maki.async.spawn(function()
    while board.win do
      local win = board.win
      local ev = win and win:recv(150) or nil
      if not win then break end
      if not ev then break end
      if ev.type == "key" and board_key(ev.key) then break end
      if ev.type == "close" then break end
      render_board()
    end
    if board.win then pcall(function() board.win:close() end) end
    board.win = nil
  end)
end

local function close_board()
  if board.win then
    pcall(function() board.win:close() end)
    board.win = nil
  end
end

local function open_board()
  if board.win and board.win:is_open() then
    board.win:show()
    return
  end
  board.buf = board.buf or maki.ui.buf()
  local size = maki.ui.terminal_size() or {}
  local cols = size.cols or 120
  board.win = maki.ui.open_win(board.buf, {
    split = "right",
    width = (cols >= 130) and 100 or "50%",
    height = "90%",
    focus = true,
    title = "metalscope board",
    footer = { { "1-5", "panel" }, { "tab", "next" }, { "h/l", "token" }, { "m", "mini" }, { "q", "close" } },
  })
  if board.win then board_loop() end
end

pcall(maki.keymap.set, { "n", "i" }, "<C-\\>", function() toggle_view() end)

maki.api.register_command({
  name = "/scope",
  description = "metalscope: board, live view, start, stop, check, or trace",
  nargs = "*",
  handler = function(opts)
    local words = opts.fargs
    local action = words[1]
    if action == "board" then
      if board.win then
        close_board()
      else
        if not live.enabled then
          live.enabled = true
          start_live()
          ensure_loop()
        end
        open_board()
        live.dirty = true
      end
    elseif action == "view" or action == "dock" then
      toggle_view()
    elseif action == "on" or action == "off" then
      run({ action }, function(_, code)
        flash(code == 0 and ("metalscope: tracing " .. action) or ("metalscope: could not turn tracing " .. action))
      end)
    elseif action == "stop" then
      run({ "omlx", "stop" }, function(_, code)
        flash(code == 0 and "metalscope: oMLX stopped" or "metalscope: could not stop oMLX")
      end)
    elseif action == "status" then
      local out = {}
      local id = maki.fn.jobstart(argv({ "status", "--json" }), {
        on_stdout = function(_, line) if line ~= "" then out[#out + 1] = line end end,
        on_exit = function(_, code)
          local status = decode(table.concat(out, "\n"))
          if code ~= 0 or not status then
            flash("metalscope: status failed")
            return
          end
          local o = status.omlx or {}
          local names = {}
          for _, model in ipairs(o.models or {}) do names[#names + 1] = model.name end
          flash("metalscope: oMLX " .. (o.up and "up" or "stopped") .. " · " ..
                (#names > 0 and table.concat(names, ", ") or "no models"))
        end,
      })
      if not id then flash("metalscope: could not run " .. command) end
    elseif action == nil then
      flash("metalscope: /scope board · view · start [MODEL] · stop · status · on|off")
    elseif action == "start" then
      start_model(words[2] or default_model or current_model(), words[2] ~= nil)
    else
      start_model(action, true)                          -- /scope MODEL
    end
  end,
})

-- Picking a metalscope model in /model starts it, as the Pi extension does.
maki.api.create_autocmd({ "ModelChanged" }, {
  callback = function()
    local model = maki.model.get()
    if not model or model.provider ~= SLUG or model.id == last_started then return end
    last_started = model.id
    start_model(model.id, true)
  end,
})
