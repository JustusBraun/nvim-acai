local M = {}

local context = require("acai.context")
local ghost = require("acai.ghost")
local http = require("acai.http")
local providers = require("acai.providers")
local util = require("acai.util")

local request_id = 0
local current_job = nil

---Cancel any in-flight completion request.
function M.cancel()
  request_id = request_id + 1
  if current_job then
    if type(current_job) == "function" then
      current_job()
    else
      http.cancel(current_job)
    end
    current_job = nil
  end
end

---Request a new completion. Cancels any pending request first.
function M.request()
  M.cancel()

  local ctx = context.get()
  if not ctx then
    return
  end

  -- Skip if prefix is empty (no text typed yet on this line and no context)
  if ctx.prefix == "" and ctx.suffix == "" then
    return
  end

  local provider, provider_cfg = providers.resolve()

  local my_request_id = request_id

  -- Snapshot the context the completion is computed for, so a response
  -- that arrives after the user typed or moved can be discarded.
  local buf = vim.api.nvim_get_current_buf()
  local tick = vim.api.nvim_buf_get_changedtick(buf)
  local cursor = vim.api.nvim_win_get_cursor(0)

  local function show_if_valid(text)
    if my_request_id ~= request_id then
      return
    end
    current_job = nil

    if not text or text == "" then
      return
    end

    -- Only show if the editing context is unchanged since the request:
    -- still in insert mode, same buffer, no edits, cursor in place.
    local pos = vim.api.nvim_win_get_cursor(0)
    if
      vim.fn.mode() == "i"
      and vim.api.nvim_get_current_buf() == buf
      and vim.api.nvim_buf_get_changedtick(buf) == tick
      and pos[1] == cursor[1]
      and pos[2] == cursor[2]
    then
      ghost.show(text)
    end
  end

  if provider.request then
    -- FIM provider: multi-step flow (tokenize then complete)
    local ok, cancel_fn = pcall(provider.request, ctx, provider_cfg, function(err, text)
      if my_request_id ~= request_id then
        return
      end
      if err then
        current_job = nil
        vim.notify("[acai] " .. err, vim.log.levels.WARN)
        return
      end
      -- Safety-net: truncate at suffix even if the provider didn't.
      if text and ctx.suffix and ctx.suffix ~= "" then
        text = util.truncate_at_suffix(text, ctx.suffix)
      end
      show_if_valid(text)
    end)
    if not ok then
      vim.notify("[acai] " .. tostring(cancel_fn), vim.log.levels.WARN)
      return
    end
    current_job = cancel_fn
  else
    -- Standard single-step flow
    local ok, req = pcall(provider.build_request, ctx, provider_cfg)
    if not ok then
      vim.notify(tostring(req), vim.log.levels.WARN)
      return
    end

    current_job = http.post(req.url, req.headers, req.body, function(err, response)
      if my_request_id ~= request_id then
        return
      end
      current_job = nil

      if err then
        vim.notify("[acai] " .. err, vim.log.levels.WARN)
        return
      end

      local text = provider.parse_response(response)
      show_if_valid(text)
    end)
  end
end

return M
