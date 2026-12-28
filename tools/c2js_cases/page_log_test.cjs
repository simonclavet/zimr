// A page's log, tested in Node: `zig build page-log-test` runs
//     node tools/c2js_cases/page_log_test.cjs <a page that shows its log> <a page that keeps it>
// Both pages are c2js's own (`--html`), the second made with `--log-on-request`. The script that holds the log is taken
// out of each and run against stand-ins for the document, the console, the address and the timers.
'use strict';
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const [openPagePath, keptPagePath] = process.argv.slice(2);

// The page's log script: the one that wraps the console.
function logScriptOf(path) {
  const scripts = [...fs.readFileSync(path, 'utf8').matchAll(/<script>\n([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  const found = scripts.filter((script) => script.includes('console[m]'));
  assert.strictEqual(found.length, 1, `${path}: one script wraps the console`);
  return found[0];
}

// The page opened at `address`. `shown()` is what its log shows, null while it shows none.
function openPage(path, address) {
  const panels = [];
  const timers = new Map();
  let nextTimerId = 1;
  const said = [];
  const sayer = (level) => (...words) => said.push(`${level}: ${words.join(' ')}`);
  const page = {
    console: { log: sayer('log'), warn: sayer('warn'), error: sayer('error') },
    location: new URL(address),
    document: {
      createElement: () => ({ style: {}, textContent: '', scrollTop: 0, scrollHeight: 7 }),
      body: { appendChild: (panel) => panels.push(panel) },
    },
    setTimeout(call, milliseconds) {
      timers.set(nextTimerId, { call, milliseconds });
      return nextTimerId++;
    },
    clearTimeout: (id) => timers.delete(id),
  };
  page.window = page;
  vm.runInNewContext(logScriptOf(path), page);
  return {
    console: page.console,
    said,
    timers,
    shown() {
      assert.ok(panels.length <= 1, 'one panel for all lines');
      return panels.length === 1 && panels[0].style.display !== 'none' ? panels[0].textContent : null;
    },
    passTime() {
      const due = [...timers.values()];
      timers.clear();
      due.forEach((timer) => timer.call());
    },
  };
}

let checkCount = 0;
function check(name, body) {
  try {
    body();
  } catch (error) {
    error.message = `${name}: ${error.message}`;
    throw error;
  }
  checkCount += 1;
}

const plain = 'https://example.org/app/';

check('a page that shows its log does so from the first line on, and for good', () => {
  const page = openPage(openPagePath, plain);
  assert.strictEqual(page.shown(), null);
  page.console.log('one');
  page.console.warn('two', 3);
  assert.strictEqual(page.shown(), 'one\n[warn] two 3');
  assert.strictEqual(page.timers.size, 0);
});

check('a page that keeps its log shows neither a line nor a warning', () => {
  const page = openPage(keptPagePath, plain);
  page.console.log('one');
  page.console.warn('two');
  assert.strictEqual(page.shown(), null);
  assert.deepStrictEqual(page.said, ['log: one', 'warn: two'], "the browser's own console has them");
});

check('an error shows it with what was said before, for ten seconds after the last one', () => {
  const page = openPage(keptPagePath, plain);
  page.console.log('one');
  page.console.error('it broke');
  assert.strictEqual(page.shown(), 'one\n[error] it broke');
  page.console.error('again');
  assert.deepStrictEqual([...page.timers.values()].map((timer) => timer.milliseconds), [10000]);
  page.passTime();
  assert.strictEqual(page.shown(), null);
  page.console.log('two');
  assert.strictEqual(page.shown(), null);
  page.console.error('once more');
  assert.strictEqual(page.shown(), 'one\n[error] it broke\n[error] again\ntwo\n[error] once more');
});

check('`?log` behind the address shows every line, also in front of an invitation', () => {
  for (const address of ['?log', '?log#join=witty-5', '?x=1&log', '?log=1']) {
    const page = openPage(keptPagePath, plain + address);
    page.console.log('one');
    assert.strictEqual(page.shown(), 'one', address);
    assert.strictEqual(page.timers.size, 0, address);
  }
  for (const address of ['?logs', '?blog', '#log', '#join=log']) {
    const page = openPage(keptPagePath, plain + address);
    page.console.log('one');
    assert.strictEqual(page.shown(), null, address);
  }
});

check('the log keeps the last 200 lines', () => {
  const page = openPage(openPagePath, plain);
  for (let line = 1; line <= 250; line += 1) {
    page.console.log(`line ${line}`);
  }
  const lines = page.shown().split('\n');
  assert.strictEqual(lines.length, 200);
  assert.strictEqual(lines[0], 'line 51');
});

console.log(`page-log-test: ${checkCount} checks passed`);
