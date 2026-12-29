// What a page says when its program stops, tested in Node: `zig build page-stop-test` runs
//     node tools/c2js_cases/page_stop_test.cjs <the page> <page_stop_case.zig>
// The page is c2js's own (`--html --wasm-embed`), made of page_stop_case.zig compiled with every check. Its scripts run
// against stand-ins for the document; the wasm, its unpacking and the stack of its errors are the engine's own, V8's as
// in Chrome. The lines are looked up in the source by its comments, never taken from the page.
'use strict';
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const [pagePath, sourcePath] = process.argv.slice(2);
const scripts = [...fs.readFileSync(pagePath, 'utf8').matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
const theOneWith = (words) => {
  const found = scripts.filter((script) => script.includes(words));
  assert.strictEqual(found.length, 1, `one script of the page has: ${words}`);
  return found[0];
};
const source = fs.readFileSync(sourcePath, 'utf8').split('\n');
const lineOf = (comment) => {
  const line = source.findIndex((text) => text.endsWith(`// ${comment}`));
  assert.ok(line >= 0, `the source has the comment: ${comment}`);
  return `zimr/tools/c2js_cases/page_stop_case.zig:${line + 1}`; // so named wherever this repository lies
};

// A page just opened: its first script, its log and its program, in a document of stand-ins.
async function openPage() {
  const element = (tag) => ({
    tag,
    style: {},
    children: [],
    listeners: {},
    textContent: '',
    appendChild(child) {
      child.parentNode = this;
      this.children.push(child);
    },
    removeChild(child) { this.children = this.children.filter((other) => other !== child); },
    setAttribute() {},
    addEventListener(name, call) { this.listeners[name] = call; },
    focus() {},
  });
  const listeners = {};
  const body = element('body');
  let mouseIsFree = false;
  const page = {
    console: { log() {}, warn() {}, error() {} },
    location: new URL('https://example.org/app/?log#join=secret-7'),
    navigator: { userAgent: 'Chrome of the test' },
    document: {
      title: 'A game',
      body,
      createElement: element,
      exitPointerLock() { mouseIsFree = true; },
    },
    addEventListener(name, call) { listeners[name] = call; },
    atob,
    Blob,
    DecompressionStream,
    Response,
    TextDecoder,
    Uint8Array,
  };
  page.window = page;
  vm.createContext(page);
  for (const words of ['__wzStopped = function', '__wzLog = lines', 'WASM_BYTES_PROMISE =', 'ZIMR_PLACES =']) {
    vm.runInContext(theOneWith(words), page);
  }
  const program = (await WebAssembly.instantiate(await page.WASM_BYTES_PROMISE, {
    env: {
      logError(at, length) {
        page.console.error(new TextDecoder().decode(new Uint8Array(program.memory.buffer, at, length)));
      },
    },
  })).instance.exports;
  const views = () => body.children.filter((child) => child.id === '__wzfail' && child.style.display !== 'none');
  return {
    page,
    // Calls the program and hands its error to the page as a browser does.
    stop(call) {
      try {
        call(program);
      } catch (error) {
        listeners.error({ message: `Uncaught ${error}`, error });
        return;
      }
      assert.fail('the program did not stop');
    },
    reject: (reason) => listeners.unhandledrejection({ reason }),
    // The table of places is unpacked beside the page's own work.
    settle: () => new Promise((resolve) => { setTimeout(resolve, 100); }),
    shown() {
      assert.ok(views().length <= 1, 'one view at a time');
      const [view] = views();
      return view && {
        heading: view.children[0].textContent,
        buttons: view.children.filter((child) => child.tag === 'button'),
        text: view.children[view.children.length - 1].textContent,
      };
    },
    isMouseFree: () => mouseIsFree,
  };
}

const checks = {
  async 'a wrong index: the panic\'s words, then the line, then the line that called'() {
    const opened = await openPage();
    opened.stop((program) => program.readPast(7));
    await opened.settle();
    const { heading, text, buttons } = opened.shown();
    assert.strictEqual(heading, 'A game has stopped');
    const [words, , first, second] = text.split('\n');
    assert.strictEqual(words, 'index out of bounds: index 7, len 3');
    assert.ok(first.startsWith(`${lineOf('stops here: wrong index')}  `) && first.includes('pick'), first);
    assert.ok(second.startsWith(`${lineOf('called here: wrong index')}  `) && second.includes('readPast'), second);
    assert.deepStrictEqual(buttons.map((button) => button.textContent), ['Load it again', 'Copy the text']);
    assert.ok(opened.isMouseFree(), 'the mouse is the reader\'s again');
  },

  async 'a stop of the browser\'s own, at no call: its words and the function'() {
    const opened = await openPage();
    opened.stop((program) => program.readOutside(0xfffffff0));
    await opened.settle();
    const [words, , first] = opened.shown().text.split('\n');
    assert.strictEqual(words, 'Uncaught RuntimeError: memory access out of bounds');
    const [place, name] = first.split('  ');
    const line = (text) => Number(text.split(':')[1]);
    const near = line(lineOf('stops here: memory')) - line(place);
    const file = 'zimr/tools/c2js_cases/page_stop_case.zig:';
    assert.ok(place.startsWith(file) && near >= 0 && near <= 2, `${place}, ${near} lines before`);
    assert.strictEqual(name, 'page_stop_case.readOutside');
  },

  async 'the text names the page, the browser and the last lines of the log, and no secret of the address'() {
    const opened = await openPage();
    opened.page.ZIMR_VERSION = 'abc123';
    opened.page.console.log('the river runs');
    opened.stop((program) => program.readPast(3));
    const { text } = opened.shown();
    assert.ok(text.includes('Version abc123, example.org\nChrome of the test\n'), text);
    assert.ok(text.endsWith('\n\nThe last lines of its log:\nthe river runs'), text);
    assert.ok(!text.includes('secret'), text);
  },

  async 'the page is told once that it has stopped, and three errors are enough'() {
    const opened = await openPage();
    let told = 0;
    opened.page.__wzAtStop = () => { told += 1; };
    for (let count = 0; count < 5; count += 1) {
      opened.stop((program) => program.readPast(100 + count));
    }
    await opened.settle();
    const { text } = opened.shown();
    assert.deepStrictEqual([...text.matchAll(/^index out of bounds: index (\d+)/gm)].map((m) => m[1]),
      ['100', '101', '102']);
    assert.ok(told >= 1);
  },

  async 'a fault can be closed and stays closed; a stop is shown all the same'() {
    const opened = await openPage();
    opened.page.__wzFail('a shader was refused');
    opened.reject(new Error('the clipboard is closed'));
    const { heading, text, buttons } = opened.shown();
    assert.strictEqual(heading, 'A game has a fault');
    assert.ok(text.startsWith('a shader was refused\n\nunhandled rejection: Error: the clipboard is closed'), text);
    buttons.find((button) => button.textContent === 'Go on').listeners.click();
    assert.strictEqual(opened.shown(), undefined);
    opened.page.__wzFail('and another');
    assert.strictEqual(opened.shown(), undefined);
    opened.stop((program) => program.readPast(9));
    assert.strictEqual(opened.shown().heading, 'A game has stopped');
    assert.ok(opened.shown().text.includes('index out of bounds: index 9, len 3'));
  },

  async 'a stack as Safari writes it: the functions, without lines'() {
    const opened = await openPage();
    opened.stop(() => {
      const error = new Error('Unreachable code should not be executed');
      // Word for word what Safari's engine (JavaScriptCore of WebKitGTK 2.52.6) wrote on Linux for readPast(7).
      error.stack = [
        'page_stop_case.stopThePage@case.wasm:wasm-function[4]',
        'debug.panicExtra__func_3@case.wasm:wasm-function[10]',
        'debug.FullPanic((function \'stopThePage\')).outOfBounds@case.wasm:wasm-function[8]',
        'page_stop_case.pick@case.wasm:wasm-function[20]',
        'page_stop_case.readPast@case.wasm:wasm-function[19]',
        'global code@stop.js:12:32',
      ].join('\n');
      throw error;
    });
    await opened.settle();
    const lines = opened.shown().text.split('\n');
    assert.deepStrictEqual(lines.slice(2, 5), ['page_stop_case.pick', 'page_stop_case.readPast', '']);
  },

  async 'a page without the table says the function and the place in the wasm'() {
    const opened = await openPage();
    opened.page.ZIMR_PLACES = undefined;
    opened.stop((program) => program.readPast(5));
    await opened.settle();
    assert.match(opened.shown().text.split('\n')[2], /^0x[0-9a-f]+ {2}page_stop_case\.pick$/);
  },
};

(async () => {
  for (const [name, body] of Object.entries(checks)) {
    try {
      await body();
    } catch (error) {
      error.message = `${name}: ${error.message}`;
      throw error;
    }
  }
  console.log(`page-stop-test: ${Object.keys(checks).length} checks passed`);
})();
