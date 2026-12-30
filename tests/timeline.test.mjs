import test from 'node:test';
import assert from 'node:assert/strict';
import {timeline} from '../src/timeline.mjs';
test('exact frame allocation', () => {
  assert.deepEqual(timeline({fps:30, scenes:[{id:'technical',seconds:5},{id:'head',seconds:5}]}),[{id:'technical',from:0,frames:150},{id:'head',from:150,frames:150}]);
});
test('reject fractional frames and unknown scenes', () => {
  assert.throws(()=>timeline({fps:30,scenes:[{id:'head',seconds:0.01}]}));
  assert.throws(()=>timeline({fps:30,scenes:[{id:'unknown',seconds:1}]}));
});
