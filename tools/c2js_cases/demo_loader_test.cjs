// The landing page's demo loader, tested in Node: `zig build demo-loader-test` runs
//     node tools/c2js_cases/demo_loader_test.cjs <the loader's program>
// `src/web/demo_loader.zig`, carried to JavaScript by c2js with `--start-on-load` - the program as the page loads it -
// runs against stand-ins for what it touches: the document and its boxes (each a `<figure data-demo>` holding one
// frame), two IntersectionObservers whose callbacks the test calls, `setTimeout`, `matchMedia` and the console.
// It checks what the plan asks of the loader (src/notes/readmev2_plan.md, 3.3): nothing starts before the document is
// read; a box in view starts its demo once the page holds still, in a new frame titled as the box's and allowed
// fullscreen; never more than three run with a mouse, two with a finger; room is made by stopping the running demo
// out of view seen least recently, never one in view; a box far away stops its demo, and the room goes to a box
// waiting in view; each caption gains a "fullscreen" link where the browser has fullscreen, and a click on it takes the
// box's frame fullscreen; and a demo's page, once loaded in its box, hides its own fullscreen button and its log.
'use strict';
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');

const [loaderProgramPath] = process.argv.slice(2);
const loaderProgram = fs.readFileSync(loaderProgramPath, 'utf8');

// What the loader asks of the page, as `src/web/demo_loader.zig` spells it.
const settleMilliseconds = 300;
const inViewMargin = '-25% 0px';
const nearMargin = '100% 0px';

// ---- The stand-in page ----

// A page of `boxCount` boxes, the loader's program loaded into it and its document read. `fullscreen` is what the
// document says of it: nothing at all where the browser has no fullscreen for pages (Safari on iPhone).
function loadPage(boxCount, coarsePointer, fullscreen = { fullscreenEnabled: true }) {
  let nextTimerId = 1;
  const timers = new Map();
  const documentListeners = [];
  const errors = [];
  const observers = [];
  class Element {
    constructor() {
      this.listeners = {};
      this.calls = [];
    }
    addEventListener(type, listener) {
      assert.strictEqual(this.listeners[type], undefined, `one ${type} listener`);
      this.listeners[type] = listener;
    }
  }
  class Frame extends Element {
    constructor(title) {
      super();
      this.title = title;
      this.box = null;
    }
    requestFullscreen() {
      assert.ok(this.box, 'a frame no box holds was asked to go fullscreen');
      this.calls.push('requestFullscreen');
    }
    focus() {
      this.calls.push('focus');
    }
    replaceWith(other) {
      assert.ok(this.box, 'a frame no box holds was replaced');
      other.box = this.box;
      this.box.frame = other;
      this.box = null;
    }
  }
  class Box {
    constructor(index) {
      this.demo = `demo_${index}/`;
      this.frame = new Frame(`demo ${index}`);
      this.frame.box = this;
      // The caption's own links: the demo's page, and what the loader puts before it.
      this.openLink = { href: `https://site/demo_${index}/`, before: (...nodes) => this.added.push(nodes) };
      this.added = [];
    }
    getAttribute(name) {
      assert.strictEqual(name, 'data-demo');
      return this.demo;
    }
    querySelector(selector) {
      if (selector === "figcaption a[href$='/']") {
        return this.openLink;
      }
      assert.strictEqual(selector, 'iframe');
      return this.frame;
    }
  }
  const boxes = Array.from({ length: boxCount }, (_, index) => new Box(index));
  class IntersectionObserver {
    constructor(callback, options) {
      this.callback = callback;
      this.options = options;
      this.targets = [];
      observers.push(this);
    }
    observe(target) {
      this.targets.push(target);
    }
  }
  const page = {
    document: {
      readyState: 'loading',
      ...fullscreen,
      addEventListener(type, listener) {
        documentListeners.push({ type, listener });
      },
      querySelectorAll(selector) {
        assert.strictEqual(selector, 'figure[data-demo]');
        return boxes;
      },
      createElement(tag) {
        if (tag === 'a') {
          return new Element();
        }
        assert.strictEqual(tag, 'iframe');
        return new Frame(undefined);
      },
    },
    IntersectionObserver,
    matchMedia(query) {
      assert.strictEqual(query, '(pointer: coarse)');
      return { matches: coarsePointer };
    },
    setTimeout(callback, milliseconds) {
      assert.strictEqual(milliseconds, settleMilliseconds);
      const id = nextTimerId++;
      timers.set(id, callback);
      return id;
    },
    clearTimeout(id) {
      timers.delete(id);
    },
    console: { error: (message) => errors.push(String(message)), log: console.log, warn: console.warn },
    atob,
    TextDecoder,
    TextEncoder,
  };
  vm.createContext(page);
  vm.runInContext(loaderProgram, page);
  assert.strictEqual(observers.length, 0, 'the loader waits for the document to be read');
  assert.strictEqual(documentListeners.length, 1);
  assert.strictEqual(documentListeners[0].type, 'DOMContentLoaded');
  page.document.readyState = 'interactive';
  documentListeners[0].listener();

  // Each pair: [a box's index, whether the observer finds it intersecting its root].
  const entriesOf = (pairs) => pairs.map(([index, isIntersecting]) => ({ target: boxes[index], isIntersecting }));
  return {
    boxes,
    observers,
    errors,
    timers,
    view(pairs) {
      observers[0].callback(entriesOf(pairs), observers[0]);
    },
    near(pairs) {
      observers[1].callback(entriesOf(pairs), observers[1]);
    },
    // The page holds still: the one settle timer pending fires.
    settle() {
      assert.strictEqual(timers.size, 1, 'one settle timer pending');
      const [[id, callback]] = timers;
      timers.delete(id);
      callback();
    },
    running() {
      return boxes.flatMap((box, index) => (box.frame.src ? [index] : []));
    },
    // A click on the "fullscreen" of box `index`'s caption: whether the link's own way was prevented.
    clickFullscreen(index) {
      const [link] = boxes[index].added[0];
      let prevented = false;
      link.closest = (selector) => {
        assert.strictEqual(selector, 'figure');
        return boxes[index];
      };
      link.listeners.click({
        currentTarget: link,
        preventDefault() {
          prevented = true;
        },
      });
      return prevented;
    },
  };
}

// ---- The checks ----

let checkCount = 0;
function check(label, body) {
  body();
  checkCount += 1;
}

check('started once the document is read: two observers, their margins, every box watched by both', () => {
  const page = loadPage(6, false);
  assert.strictEqual(page.observers.length, 2);
  assert.strictEqual(page.observers[0].options.rootMargin, inViewMargin);
  assert.strictEqual(page.observers[1].options.rootMargin, nearMargin);
  for (const observer of page.observers) {
    assert.deepStrictEqual(observer.targets, page.boxes);
  }
  assert.deepStrictEqual(page.running(), []);
  assert.deepStrictEqual(page.errors, []);
});

check('a box in view starts once the page holds still, in a new frame titled as its box and allowed fullscreen', () => {
  const page = loadPage(6, false);
  page.view([[0, true], [1, false], [2, false], [3, false], [4, false], [5, false]]);
  assert.deepStrictEqual(page.running(), [], 'nothing starts before the page holds still');
  page.settle();
  assert.deepStrictEqual(page.running(), [0]);
  const frame = page.boxes[0].frame;
  assert.strictEqual(frame.src, 'demo_0/');
  assert.strictEqual(frame.allow, 'autoplay; fullscreen');
  assert.strictEqual(frame.title, 'demo 0');
});

check('changes in a row leave one timer: each pushes the start back', () => {
  const page = loadPage(6, false);
  page.view([[0, true]]);
  page.view([[1, true]]);
  page.view([[2, true]]);
  assert.strictEqual(page.timers.size, 1);
  page.settle();
  assert.deepStrictEqual(page.running(), [0, 1, 2]);
});

check('three at most with a mouse: the running demo out of view seen least recently is stopped for room', () => {
  const page = loadPage(6, false);
  page.view([[0, true]]);
  page.settle();
  page.view([[0, false], [1, true], [2, true]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [0, 1, 2]);
  page.view([[1, false], [2, false], [3, true]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [1, 2, 3], 'box 0 came into view first: it is stopped');
  assert.strictEqual(page.boxes[0].frame.src, undefined, 'an empty frame in its box');
  assert.strictEqual(page.boxes[0].frame.title, 'demo 0', 'the empty frame keeps the title');
});

check('a demo in view is never stopped for another: the newcomer waits, and starts when one leaves the view', () => {
  const page = loadPage(6, false);
  page.view([[0, true], [1, true], [2, true]]);
  page.settle();
  page.view([[3, true]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [0, 1, 2], 'box 3 waits: every running demo is in view');
  page.view([[1, false]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [0, 2, 3], 'box 1 left the view: box 3 takes its room');
});

check('a box far away stops its demo, and the room goes to a box waiting in view', () => {
  const page = loadPage(6, false);
  page.view([[0, true], [1, true], [2, true], [3, true]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [0, 1, 2]);
  page.view([[0, false]]);
  page.near([[0, false]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [1, 2, 3]);
  page.near([[4, false], [5, false]]);
  assert.strictEqual(page.timers.size, 0, 'stopping nothing arms no timer');
});

check('two at most with a coarse pointer', () => {
  const page = loadPage(6, true);
  page.view([[0, true], [1, true], [2, true]]);
  page.settle();
  assert.deepStrictEqual(page.running(), [0, 1]);
});

check('each caption gains one "fullscreen" before its "open", where the browser has fullscreen', () => {
  const page = loadPage(6, false);
  page.boxes.forEach((box, index) => {
    assert.strictEqual(box.added.length, 1);
    const [link, separator] = box.added[0];
    assert.strictEqual(link.textContent, 'fullscreen');
    assert.strictEqual(link.href, `https://site/demo_${index}/`, 'without the loader the link would open the demo');
    assert.strictEqual(separator, ' \u00b7 ');
  });
  for (const without of [{}, { fullscreenEnabled: false }]) {
    const plain = loadPage(6, true, without);
    assert.deepStrictEqual(plain.boxes.map((box) => box.added.length), [0, 0, 0, 0, 0, 0]);
  }
});

check('a click on "fullscreen" takes the running frame fullscreen and gives it the keyboard', () => {
  const page = loadPage(6, false);
  page.view([[2, true]]);
  page.settle();
  const frame = page.boxes[2].frame;
  assert.strictEqual(page.clickFullscreen(2), true);
  assert.strictEqual(page.boxes[2].frame, frame, 'the running demo goes on, in the same frame');
  assert.deepStrictEqual(frame.calls, ['requestFullscreen', 'focus']);
});

check('a click on "fullscreen" starts a demo that was not running, with the room the rule gives it', () => {
  const page = loadPage(6, false);
  page.view([[0, true], [1, true], [2, true]]);
  page.settle();
  page.view([[0, false], [3, true]]);
  assert.strictEqual(page.clickFullscreen(3), true);
  assert.deepStrictEqual(page.running(), [1, 2, 3]);
  assert.deepStrictEqual(page.boxes[3].frame.calls, ['requestFullscreen', 'focus']);
  // Every running demo in view: no room, so the link opens the demo's own page, as a link does.
  assert.strictEqual(page.clickFullscreen(4), false);
  assert.deepStrictEqual(page.running(), [1, 2, 3]);
});

check("a demo's page hides its own fullscreen button and its log once loaded in its box", () => {
  const page = loadPage(6, false);
  page.view([[0, true]]);
  page.settle();
  const frame = page.boxes[0].frame;
  const styles = [];
  frame.contentDocument = {
    createElement(tag) {
      assert.strictEqual(tag, 'style');
      return {};
    },
    documentElement: { appendChild: (style) => styles.push(style.textContent) },
  };
  frame.listeners.load({ target: frame });
  assert.strictEqual(styles.length, 1);
  assert.ok(styles[0].includes('#fsbtn') && styles[0].includes('99997'), styles[0]);
  // A page out of reach is left as it is.
  frame.contentDocument = null;
  frame.listeners.load({ target: frame });
  assert.strictEqual(styles.length, 1);
});

check('at the loader limit (128 boxes): every box is watched with no error', () => {
  const page = loadPage(128, false);
  assert.strictEqual(page.observers.length, 2);
  assert.strictEqual(page.observers[0].targets.length, 128);
  assert.deepStrictEqual(page.errors, []);
});

check('more boxes than the loader holds: an error in the console, and nothing watched', () => {
  const page = loadPage(129, false);
  assert.strictEqual(page.observers.length, 0);
  assert.strictEqual(page.errors.length, 1);
  assert.ok(page.errors[0].includes('more demo boxes'), page.errors[0]);
});

console.log(`demo-loader-test: ${checkCount} checks passed`);
