-- FIM provider tests using code from discrete_motifs.cu.
-- Tests byte-fallback decoding, suffix truncation, and that completions
-- don't leak the suffix text.
--
-- Scenario: cursor is in the MIDDLE of "g.get_edge_table" — after "get_ed".
-- The suffix starts with "ge_table(ori_edge_t_name);".
-- The model should predict "ge_table(ori_edge_t_name);" but may leak
-- additional suffix lines. Truncation must keep the valid completion
-- and remove the leak.
local H = dofile(vim.env.ACAI_TEST_DIR .. "/helpers.lua")

vim.env.VLLM_API_KEY = "test-key"
local fake = H.fake_http()

local config = require("acai.config")
config.merge({
  provider = "fim",
  completion = { max_context_chars = 16000, auto_trigger = false },
  providers = {
    fim = {
      api_key_env = "VLLM_API_KEY",
      api_base = "http://127.0.0.1:8282/v1",
      model = "deepseek-coder",
      fim_format = "deepseek",
      max_tokens = 64,
      temperature = 0.0,
      single_line = true,
    },
  },
})

local completion = require("acai.completion")
local ghost = require("acai.ghost")

-- Code from discrete_motifs.cu (comments stripped).
-- Line 22 has the cursor in the middle: g.get_ed|ge_table(ori_edge_t_name);
local lines = {
  '#include "discrete_motifs.h"',
  '#include "discrete_motifs_kernel.h"',
  "",
  "#include <cstdio>",
  "#include <cstdlib>",
  "#include <string>",
  "",
  "void snap_degree(Graph &g, const std::string &snap_suffix,",
  "                 const std::string &normalization,",
  "                 const std::string &version_suffix) {",
  "",
  '  if (!g.has_register("snapshot_registry")) {',
  '    fprintf(stderr, "Graph does not have a snapshot registry.\\n");',
  "    return;",
  "  }",
  "",
  '  std::string snap_t_name = "snapshots_" + snap_suffix;',
  "  SnapshotTable snap_table = g.get_snapshot_table(snap_t_name);",
  "  std::string node_t_name = snap_table.node_table;",
  "  NodeTable node_t = g.get_node_table(node_t_name);",
  "  std::string ori_edge_t_name = snap_table.original_edge_table;",
  "  EdgeTable ori_edge_t = g.get_edge_table(ori_edge_t_name);",
  "",
  '  NumericColumn d_node_id = node_t.node_id.column->copy_to_device("cuda");',
  "  NumericColumn d_node_offset =",
  '      snap_table.struct_columns["node_offsets"]->copy_to_device("cuda");',
  "",
  '  NumericColumn d_source = ori_edge_t.source.column->copy_to_device("cuda");',
  '  NumericColumn d_target = ori_edge_t.target.column->copy_to_device("cuda");',
  "  NumericColumn d_edge_offset =",
  '      snap_table.struct_columns["edge_offsets"]->copy_to_device("cuda");',
  "",
  "  size_t node_t_size = node_t.node_id.column->get_size();",
  "  size_t n_snapshots = snap_table.struct_columns[\"node_offsets\"]->get_size();",
  "",
  "  NumericColumn d_degree_col =",
  '      g.get_or_alloc_column(node_t_name + "/degree", node_t_size, SqlType::REAL)',
  '          ->copy_to_device("cuda");',
  "}",
}

vim.api.nvim_buf_set_lines(0, 0, -1, false, lines)

-- Cursor position: line 22, right after "g.get_ed" (col 33, 0-indexed).
-- "  EdgeTable ori_edge_t = g.get_ed" = 33 chars
-- suffix starts with "ge_table(ori_edge_t_name);"
local CURSOR_LINE = 22
local CURSOR_COL = 33

-- Helper: build a vLLM completions response with byte-fallback chars.
-- Ċ (U+010A) = \n, Ġ (U+0120) = space
local function fim_response(raw_text)
  return vim.json.encode({
    id = "test",
    model = "deepseek-coder",
    choices = {
      { index = 0, text = raw_text, finish_reason = "stop" },
    },
  })
end

local NL = vim.fn.nr2char(0x010A)
local SP = vim.fn.nr2char(0x0120)

local EXPECTED = "ge_table(ori_edge_t_name);"

-- Test 1: model generates correct completion + leaked suffix with
-- byte-fallback chars (first line of suffix). Truncation must keep
-- the valid completion and remove the leak.
H.seq({
  function()
    vim.api.nvim_win_set_cursor(0, { CURSOR_LINE, CURSOR_COL })
    vim.cmd("startinsert")
  end,
  function()
    completion.request()
  end,
  function()
    H.eq(#fake.posts, 1, "test 1: request captured")
    -- Model generates "ge_table(ori_edge_t_name);" (correct) then leaks
    -- the next suffix line with byte-fallback chars (no real spaces).
    local leaked = EXPECTED .. NL .. NL .. SP .. SP ..
      "NumericColumn" .. SP .. "d_node_id" .. SP .. "=" .. SP ..
      "node_t.node_id.column->copy_to_device(\"cuda\");"
    fake.posts[1].cb(nil, fim_response(leaked))
  end,
  function()
    H.ok(ghost.is_visible(), "test 1: ghost must show valid completion")
    H.eq(ghost.get_suggestion(), EXPECTED,
      "test 1: suffix leak removed, valid completion kept")
  end,

  -- Test 2: model generates a suffix line that is NOT the first line.
  -- The model skips d_node_id and generates d_source directly.
  -- Truncation must catch ANY suffix line, not just the first.
  function()
    ghost.clear()
    completion.request()
  end,
  function()
    H.eq(#fake.posts, 2, "test 2: request captured")
    -- Model generates d_source line (a later suffix line) with no spaces
    local leaked = EXPECTED .. NL .. NL .. SP .. SP ..
      "NumericColumn" .. SP .. "d_source" .. SP .. "=" .. SP ..
      "ori_edge_t.source.column->copy_to_device(\"cuda\");" .. NL .. SP .. SP ..
      "NumericColumn" .. SP .. "d_target" .. SP .. "=" .. SP ..
      "ori_edge_t.target.column->copy_to_device(\"cuda\");"
    fake.posts[2].cb(nil, fim_response(leaked))
  end,
  function()
    H.ok(ghost.is_visible(), "test 2: ghost must show valid completion")
    H.eq(ghost.get_suggestion(), EXPECTED,
      "test 2: suffix leak (non-first line) removed, valid completion kept")
  end,

  -- Test 3: model generates valid completion with no suffix leak.
  -- Should show the ghost text unchanged.
  function()
    ghost.clear()
    completion.request()
  end,
  function()
    H.eq(#fake.posts, 3, "test 3: request captured")
    local valid = EXPECTED
    fake.posts[3].cb(nil, fim_response(valid))
  end,
  function()
    H.ok(ghost.is_visible(), "test 3: valid completion must show ghost")
    H.eq(ghost.get_suggestion(), EXPECTED,
      "test 3: correct suggestion text")
  end,

  -- Test 4: model generates multi-line completion. With single_line=true,
  -- only the first line must be shown.
  function()
    ghost.clear()
    completion.request()
  end,
  function()
    H.eq(#fake.posts, 4, "test 4: request captured")
    -- Model generates 3 lines, only first should be kept
    local multiline = EXPECTED .. NL .. SP .. SP ..
      "NumericColumn d_node_id = ...;" .. NL .. SP .. SP ..
      "NumericColumn d_node_offset = ...;"
    fake.posts[4].cb(nil, fim_response(multiline))
  end,
  function()
    H.ok(ghost.is_visible(), "test 4: ghost must show first line")
    H.eq(ghost.get_suggestion(), EXPECTED,
      "test 4: multi-line truncated to single line")
    H.ok(not ghost.get_suggestion():find("\n", 1, true),
      "test 4: no newline in suggestion")
  end,

  function()
    H.finish()
  end,
})
