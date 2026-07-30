local M = {}

local shared = require("acai.providers")
local http = require("acai.http")
local util = require("acai.util")

---Codestral FIM special token IDs (from mistral-common).
local CODESTRAL_BOS = 1
local CODESTRAL_PREFIX = 11
local CODESTRAL_SUFFIX = 13
local CODESTRAL_EOS = 2

---DeepSeek FIM special tokens (recognized as single tokens by vLLM).
local DEEPSEEK_BOS = "<｜begin▁of▁sentence｜>"
local DEEPSEEK_FIM_BEGIN = "<｜fim▁begin｜>"
local DEEPSEEK_FIM_HOLE = "<｜fim▁hole｜>"
local DEEPSEEK_FIM_END = "<｜fim▁end｜>"
local DEEPSEEK_FIM_END_ID = 32017

---Multi-step FIM request for Codestral (vLLM doesn't recognize its FIM tokens
---as special, so we tokenize via /tokenize and send token IDs).
---FIM token order (from mistral-common InstructTokenizerV2.encode_fim):
---  [BOS, SUFFIX, suffix_tokens, PREFIX, prefix_tokens]
---@param ctx table {prefix, suffix, filetype, filename}
---@param cfg table
---@param headers table
---@param base string
---@param root string
---@param callback function(err: string|nil, text: string|nil)
---@return function cancel_fn
local function request_codestral(ctx, cfg, headers, base, root, callback)
  local jobs = {}
  local cancelled = false

  local function cancel()
    cancelled = true
    for _, job in ipairs(jobs) do
      if job then
        http.cancel(job)
      end
    end
  end

  local function tokenize(text, cb)
    local body = vim.json.encode({
      model = cfg.model,
      prompt = text,
      add_special_tokens = false,
    })
    return http.post(root .. "/tokenize", headers, body, function(err, resp)
      if cancelled then
        return
      end
      if err then
        cb(err, nil)
        return
      end
      local ok, data = pcall(vim.json.decode, resp)
      if not ok or not data or not data.tokens then
        cb("failed to parse tokenize response", nil)
        return
      end
      cb(nil, data.tokens)
    end)
  end

  ---Tokenize with the infilling trick (mistral-common _encode_infilling).
  ---Encodes "☺" + text and strips the first 2 tokens (the ☺ marker tokens),
  ---so the text is not prefixed with a SentencePiece ▁ (word-start) marker.
  local function tokenize_infill(text, cb)
    local body = vim.json.encode({
      model = cfg.model,
      prompt = "☺" .. text,
      add_special_tokens = false,
    })
    return http.post(root .. "/tokenize", headers, body, function(err, resp)
      if cancelled then
        return
      end
      if err then
        cb(err, nil)
        return
      end
      local ok, data = pcall(vim.json.decode, resp)
      if not ok or not data or not data.tokens then
        cb("failed to parse tokenize response", nil)
        return
      end
      local tokens = {}
      for i = 3, #data.tokens do
        tokens[#tokens + 1] = data.tokens[i]
      end
      cb(nil, tokens)
    end)
  end

  ---Split prefix into (before_last_word, last_word) so the last word can be
  ---tokenized with the infilling trick.
  local function split_prefix(prefix)
    if prefix == "" or prefix:match("%s$") then
      return prefix, nil
    end
    local before, last = prefix:match("^(.-)(%S+)$")
    if not last then
      return prefix, nil
    end
    return before, last
  end

  local prefix_before, prefix_last = split_prefix(ctx.prefix)

  jobs[1] = tokenize(prefix_before, function(err, prefix_before_tokens)
    if cancelled then
      return
    end
    if err then
      callback(err, nil)
      return
    end

    local function after_prefix_last(last_tokens)
      jobs[3] = tokenize_infill(ctx.suffix, function(err3, suffix_tokens)
        if cancelled then
          return
        end
        if err3 then
          callback(err3, nil)
          return
        end

        local prefix_tokens = {}
        for _, t in ipairs(prefix_before_tokens) do
          prefix_tokens[#prefix_tokens + 1] = t
        end
        for _, t in ipairs(last_tokens or {}) do
          prefix_tokens[#prefix_tokens + 1] = t
        end

        local fim_ids = { CODESTRAL_BOS, CODESTRAL_SUFFIX }
        for _, t in ipairs(suffix_tokens) do
          fim_ids[#fim_ids + 1] = t
        end
        fim_ids[#fim_ids + 1] = CODESTRAL_PREFIX
        for _, t in ipairs(prefix_tokens) do
          fim_ids[#fim_ids + 1] = t
        end

        local stop = nil
        if ctx.suffix and ctx.suffix ~= "" then
          stop = { ctx.suffix }
        end

        local body = vim.json.encode({
          model = cfg.model,
          prompt = fim_ids,
          add_special_tokens = false,
          max_tokens = cfg.max_tokens,
          temperature = cfg.temperature,
          stop = stop,
          stop_token_ids = { CODESTRAL_EOS },
        })

        jobs[4] = http.post(base .. "/completions", headers, body, function(err4, resp4)
          if cancelled then
            return
          end
          if err4 then
            callback(err4, nil)
            return
          end
          local text = M.parse_response(resp4)
          if text then
            text = util.truncate_at_suffix(text, ctx.suffix)
          end
          callback(nil, text)
        end)
      end)
    end

    if prefix_last then
      jobs[2] = tokenize_infill(prefix_last, function(err2, last_tokens)
        if cancelled then
          return
        end
        if err2 then
          callback(err2, nil)
          return
        end
        after_prefix_last(last_tokens)
      end)
    else
      after_prefix_last(nil)
    end
  end)

  return cancel
end

---Single-step FIM request for DeepSeek-Coder (vLLM recognizes its FIM tokens
---as special, so we can send a text prompt directly).
---FIM format: [BOS] [fim_begin] prefix [fim_hole] suffix [fim_end]
---@param ctx table {prefix, suffix, filetype, filename}
---@param cfg table
---@param headers table
---@param base string
---@param callback function(err: string|nil, text: string|nil)
---@return function cancel_fn
local function request_deepseek(ctx, cfg, headers, base, callback)
  local prompt = DEEPSEEK_BOS
    .. DEEPSEEK_FIM_BEGIN
    .. ctx.prefix
    .. DEEPSEEK_FIM_HOLE
    .. ctx.suffix
    .. DEEPSEEK_FIM_END

  -- Build stop strings. The generated text uses GPT-2 byte-fallback chars
  -- (Ġ=space, Ċ=newline), so the raw suffix won't match. We add both raw
  -- and byte-fallback encoded versions. We also add the first non-empty
  -- line of the suffix, which catches the common case where the model
  -- starts reproducing the suffix but diverges after the first line.
  local stop = {}
  if ctx.suffix and ctx.suffix ~= "" then
    stop[#stop + 1] = ctx.suffix
    stop[#stop + 1] = util.encode_byte_fallback(ctx.suffix)
    local first_line = ctx.suffix:match("^\n*([^\n]+)")
    if first_line and first_line ~= "" then
      stop[#stop + 1] = first_line
      stop[#stop + 1] = util.encode_byte_fallback(first_line)
    end
  end

  local body = vim.json.encode({
    model = cfg.model,
    prompt = prompt,
    add_special_tokens = false,
    max_tokens = cfg.max_tokens,
    temperature = cfg.temperature,
    stop = stop,
    stop_token_ids = { DEEPSEEK_FIM_END_ID },
  })

  local job = http.post(base .. "/completions", headers, body, function(err, resp)
    if err then
      callback(err, nil)
      return
    end
    local text = M.parse_response(resp)
    if text then
      text = util.truncate_at_suffix(text, ctx.suffix)
      -- DeepSeek often leaks suffix lines; restrict to single-line if configured
      if cfg.single_line then
        local nl = text:find("\n", 1, true)
        if nl then
          text = text:sub(1, nl - 1)
        end
      end
    end
    callback(nil, text)
  end)

  return function()
    http.cancel(job)
  end
end

---Dispatch FIM request based on fim_format config.
---@param ctx table {prefix, suffix, filetype, filename}
---@param cfg table {api_key_env, api_base, model, max_tokens, temperature, fim_format}
---@param callback function(err: string|nil, text: string|nil)
---@return function cancel_fn
function M.request(ctx, cfg, callback)
  local api_key = shared.get_api_key(cfg)
  local base = cfg.api_base
  local root = base:gsub("/v1$", "")
  local headers = {
    ["Content-Type"] = "application/json",
    ["Authorization"] = "Bearer " .. api_key,
  }

  local fmt = cfg.fim_format or "codestral"
  if fmt == "deepseek" then
    return request_deepseek(ctx, cfg, headers, base, callback)
  else
    return request_codestral(ctx, cfg, headers, base, root, callback)
  end
end

---Parse a FIM completions response.
---Decodes GPT-2 byte-fallback characters (Ġ→space, Ċ→newline) that DeepSeek's
---vLLM tokenizer returns instead of actual whitespace.
---Does NOT call clean_response (no trimming/markdown stripping) because FIM
---output is raw code where leading indentation matters.
---@param raw string JSON response
---@return string|nil completion text
function M.parse_response(raw)
  local ok, data = pcall(vim.json.decode, raw)
  if not ok or not data then
    return nil
  end
  if data.error then
    shared.notify_api_error(data.error)
    return nil
  end
  local choices = data.choices
  if not choices or #choices == 0 then
    return nil
  end
  local text = choices[1].text
  if not text or text == "" then
    return nil
  end
  local decoded = util.decode_byte_fallback(text)
  return decoded
end

return M
