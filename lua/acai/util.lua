local M = {}

---Create a debounced function that delays invoking `fn` until after `ms` milliseconds
---have elapsed since the last time the debounced function was invoked.
---@param fn function
---@param ms number
---@return function debounced, function cancel, function close
function M.debounce(fn, ms)
  local timer = vim.uv.new_timer()
  local function debounced(...)
    local args = { ... }
    timer:stop()
    timer:start(ms, 0, function()
      timer:stop()
      vim.schedule(function()
        fn(unpack(args))
      end)
    end)
  end
  local function cancel()
    timer:stop()
  end
  local function close()
    timer:stop()
    if not timer:is_closing() then
      timer:close()
    end
  end
  return debounced, cancel, close
end

---Trim leading/trailing whitespace.
---@param s string
---@return string
function M.trim(s)
  return s:match("^%s*(.-)%s*$")
end

---GPT-2 byte-to-unicode reverse mapping (lazy-initialized).
---DeepSeek's vLLM tokenizer returns byte-fallback chars (e.g. Ġ=space, Ċ=newline)
---instead of actual whitespace. This decodes them back to real bytes.
local byte_fallback_map = nil

local function init_byte_fallback_map()
  byte_fallback_map = {}
  -- GPT-2 maps non-printable bytes to unicode codepoints starting at 256:
  -- bytes 0-32   → 256-288  (includes \t=265, \n=266, \r=269, space=288)
  -- byte 127     → 289
  -- bytes 128-160 → 290-322
  -- byte 173     → 323
  for b = 0, 32 do
    byte_fallback_map[256 + b] = b
  end
  byte_fallback_map[289] = 127
  for b = 128, 160 do
    byte_fallback_map[290 + (b - 128)] = b
  end
  byte_fallback_map[323] = 173
end

---Reverse byte-fallback mapping (real byte → unicode codepoint), for encoding.
local byte_to_unicode_map = nil

local function init_byte_to_unicode_map()
  byte_to_unicode_map = {}
  for b = 0, 32 do
    byte_to_unicode_map[b] = 256 + b
  end
  byte_to_unicode_map[127] = 289
  for b = 128, 160 do
    byte_to_unicode_map[b] = 290 + (b - 128)
  end
  byte_to_unicode_map[173] = 323
end

---Decode GPT-2 byte-fallback characters (Ġ→space, Ċ→newline, ĉ→tab, etc.).
---DeepSeek's vLLM tokenizer returns these instead of actual whitespace.
---@param text string
---@return string
function M.decode_byte_fallback(text)
  if not byte_fallback_map then
    init_byte_fallback_map()
  end
  local codes = vim.fn.str2list(text)
  local result = {}
  for _, cp in ipairs(codes) do
    local b = byte_fallback_map[cp]
    if b then
      result[#result + 1] = string.char(b)
    else
      result[#result + 1] = vim.fn.nr2char(cp)
    end
  end
  return table.concat(result)
end

---Encode real whitespace to GPT-2 byte-fallback characters (space→Ġ, \n→Ċ, \t→ĉ).
---Needed for vLLM stop strings: the generated text uses byte-fallback chars,
---so the stop string must also use them to match.
---@param text string
---@return string
function M.encode_byte_fallback(text)
  if not byte_to_unicode_map then
    init_byte_to_unicode_map()
  end
  local result = {}
  for _, b in ipairs(vim.fn.str2list(text)) do
    local cp = byte_to_unicode_map[b]
    if cp then
      result[#result + 1] = vim.fn.nr2char(cp)
    else
      result[#result + 1] = vim.fn.nr2char(b)
    end
  end
  return table.concat(result)
end

---Strip all whitespace from a string (used for normalized suffix matching).
local function strip_ws(s)
  return (s:gsub("%s+", ""))
end

---Find target_nw (whitespace-stripped) in text (whitespace-stripped),
---return the original text position where the match starts, or 0.
local function find_nw_pos(text, target_nw)
  local text_nw = strip_ws(text)
  local idx = text_nw:find(target_nw, 1, true)
  if not idx then
    return 0
  end
  local count = 0
  for i = 1, #text do
    local c = text:sub(i, i)
    if not c:match("%s") then
      count = count + 1
    end
    if count == idx then
      return i
    end
  end
  return 0
end

---Truncate completion text at the first occurrence of any suffix line.
---This is a client-side fallback for when server-side stop strings don't match
---(e.g. due to byte-fallback encoding differences, or the model dropping
---spaces). The model should not reproduce the suffix; if it does, everything
---from that point is discarded.
---
---Special case: if the suffix starts with non-newline text (cursor is in the
---middle of a line), the first line of the suffix IS the valid completion.
---In that case, keep it and only remove text AFTER it.
---
---@param text string decoded completion text
---@param suffix string suffix from context
---@return string truncated text (may be empty)
function M.truncate_at_suffix(text, suffix)
  if not text or text == "" or not suffix or suffix == "" then
    return text
  end
  -- Try exact match of full suffix (entire suffix reproduced = complete leak)
  local idx = text:find(suffix, 1, true)
  if idx then
    return text:sub(1, idx - 1)
  end
  -- Determine if suffix starts mid-line (first char is not a newline).
  -- If so, the first line of the suffix is a valid completion — keep it.
  local suffix_starts_midline = suffix:sub(1, 1) ~= "\n"
  local first_suffix_line = suffix:match("^([^\n]+)")
  -- Collect non-empty suffix lines (min 10 chars to avoid false positives)
  local suffix_lines = {}
  for line in suffix:gmatch("[^\n]+") do
    local trimmed = line:match("^%s*(.-)%s*$")
    if trimmed and #trimmed >= 10 then
      suffix_lines[#suffix_lines + 1] = line
    end
  end
  -- Try exact match of each suffix line; track earliest match position
  local earliest = 0
  local earliest_line = nil
  for _, line in ipairs(suffix_lines) do
    idx = text:find(line, 1, true)
    if idx and (earliest == 0 or idx < earliest) then
      earliest = idx
      earliest_line = line
    end
  end
  if earliest > 0 then
    -- If the earliest match is the first suffix line AND suffix starts
    -- mid-line, keep the line (it's the valid completion). Remove after.
    if suffix_starts_midline and earliest_line == first_suffix_line then
      return text:sub(1, earliest + #earliest_line - 1)
    end
    -- Otherwise, remove from the match start (it's a leak)
    return text:sub(1, earliest - 1)
  end
  -- Try whitespace-normalized match of each suffix line
  for _, line in ipairs(suffix_lines) do
    local line_nw = strip_ws(line)
    if #line_nw >= 10 then
      local pos = find_nw_pos(text, line_nw)
      if pos > 0 and (earliest == 0 or pos < earliest) then
        earliest = pos
        earliest_line = line
      end
    end
  end
  if earliest > 0 then
    if suffix_starts_midline and earliest_line == first_suffix_line then
      -- Keep up to end of first suffix line (need to find end in original text)
      local end_pos = text:find("\n", earliest, true)
      if end_pos then
        return text:sub(1, end_pos - 1)
      end
      return text
    end
    return text:sub(1, earliest - 1)
  end
  return text
end

return M
