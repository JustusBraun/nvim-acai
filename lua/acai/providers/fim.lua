local M = {}

local shared = require("acai.providers")
local http = require("acai.http")

---Codestral FIM special token IDs (from mistral-common).
local BOS = 1
local PREFIX = 11
local MIDDLE = 12
local SUFFIX = 13
local EOS = 2

---Multi-step FIM request: tokenize prefix+suffix, then complete with FIM token IDs.
---FIM token order (from mistral-common InstructTokenizerV2.encode_fim):
---  [BOS, SUFFIX, suffix_tokens, PREFIX, prefix_tokens]
---The model generates the middle; we extract it by splitting on the suffix text.
---@param ctx table {prefix, suffix, filetype, filename}
---@param cfg table {api_key_env, api_base, model, max_tokens, temperature, fim_format}
---@param callback function(err: string|nil, text: string|nil)
---@return function cancel_fn
function M.request(ctx, cfg, callback)
  local api_key = shared.get_api_key(cfg)
  local base = cfg.api_base
  -- /tokenize is at the server root, not under /v1
  local root = base:gsub("/v1$", "")
  local headers = {
    ["Content-Type"] = "application/json",
    ["Authorization"] = "Bearer " .. api_key,
  }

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
  ---This makes the model treat the last word as a partial word to continue,
  ---not a complete word to follow.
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
      -- Strip the first 2 tokens (☺ marker + ▁ space prefix)
      local tokens = {}
      for i = 3, #data.tokens do
        tokens[#tokens + 1] = data.tokens[i]
      end
      cb(nil, tokens)
    end)
  end

  ---Split prefix into (before_last_word, last_word) so the last word can be
  ---tokenized with the infilling trick. Returns (prefix, nil) if the prefix
  ---ends with whitespace or is empty.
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

  -- Step 1: tokenize prefix (before last word, if any)
  jobs[1] = tokenize(prefix_before, function(err, prefix_before_tokens)
    if cancelled then
      return
    end
    if err then
      callback(err, nil)
      return
    end

    -- Step 2: tokenize prefix last word with infilling trick
    local function after_prefix_last(last_tokens)
      -- Step 3: tokenize suffix with infilling trick
      jobs[3] = tokenize_infill(ctx.suffix, function(err3, suffix_tokens)
        if cancelled then
          return
        end
        if err3 then
          callback(err3, nil)
          return
        end

        -- Combine prefix tokens: before + last_word (infill)
        local prefix_tokens = {}
        for _, t in ipairs(prefix_before_tokens) do
          prefix_tokens[#prefix_tokens + 1] = t
        end
        for _, t in ipairs(last_tokens or {}) do
          prefix_tokens[#prefix_tokens + 1] = t
        end

        -- Step 4: build FIM token IDs and call /v1/completions
        -- [BOS, SUFFIX, suffix_tokens, PREFIX, prefix_tokens]
        local fim_ids = { BOS, SUFFIX }
        for _, t in ipairs(suffix_tokens) do
          fim_ids[#fim_ids + 1] = t
        end
        fim_ids[#fim_ids + 1] = PREFIX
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
          stop_token_ids = { EOS },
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

---Parse a FIM completions response.
---@param raw string JSON response
---@return string|nil completion text
function M.parse_response(raw)
  return shared.parse_response(raw, function(data)
    local choices = data.choices
    if not choices or #choices == 0 then
      return nil
    end
    return choices[1].text
  end)
end

return M
