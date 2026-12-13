import {strict as assert} from 'node:assert';
import {test} from 'node:test';
import {reuseWorldGiFrame} from '../src/terra/gi/world/world-gi-update-schedule.ts';

test('lighting changes and periodic slots always retrace, intermediate frames may reuse',()=>{
 const sequence=Array.from({length:8},(_,i)=>reuseWorldGiFrame(4,i,i===0?undefined:'sunA','sunA'));
 assert.deepEqual(sequence,[false,true,true,true,false,true,true,true]);
 assert.equal(reuseWorldGiFrame(4,2,'sunA','sunB'),false);
 assert.equal(reuseWorldGiFrame(1,2,'sunA','sunA'),false);
 assert.throws(()=>reuseWorldGiFrame(0,2,'sunA','sunA'),RangeError);
});
