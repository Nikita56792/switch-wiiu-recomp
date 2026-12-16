#!/usr/bin/env python3
"""Compile actual production cadence helpers; simulate hardware60Hz flips."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'runtime/nvn/gx2/gx2_device.c').read_text()
present=function(s[s.index('void gx2_present(NvnTexture *tex,'):],'gx2_present')
assert 'if (!is_loading_mode &&' not in present
assert 'is_loading_mode ? 0 : 1' not in present
assert 'pace_next_deadline_ns(g_gx2.swap_interval,' in present
assert 'pace_sleep_remaining_ns(s_pace_deadline_ns, now_p)' in present
code=r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
'''
for n in ['pace_frame_period_ns','pace_next_deadline_ns','pace_sleep_remaining_ns']:
    code+=function(s,n)+'\n'
code+=r'''
static uint64_t vsync_at_or_after(uint64_t ns) {
    uint64_t tick=(ns*60ull+999999999ull)/1000000000ull;
    return tick*1000000000ull/60ull;
}
int main(void) {
    assert(pace_frame_period_ns(1)==16666666ull);
    assert(pace_frame_period_ns(2)==33333333ull);
    assert(pace_frame_period_ns(3)==50000000ull);
    assert(pace_frame_period_ns(4)==66666666ull);
    const unsigned draw_counts[]={0,1,21,59,60,500,1200,21};
    for(unsigned interval=1;interval<=4;interval++) {
        uint64_t deadline=0,flip=1000000000ull,begin=flip;
        for(unsigned frame=0;frame<180;frame++) {
            // Scene complexity affects work/profiling, never the requested cadence.
            unsigned draws=draw_counts[frame%8];
            uint64_t now=flip+(draws>=60?4000000ull:1000000ull);
            deadline=pace_next_deadline_ns(interval,deadline,flip,now);
            uint64_t sleep=pace_sleep_remaining_ns(deadline,now);
            if(interval==1)assert(deadline==0 && sleep==0);
            uint64_t next=vsync_at_or_after(now+sleep);
            uint64_t delta=next-flip,expected=pace_frame_period_ns(interval);
            assert(delta>=expected && delta<=expected+1);
            flip=next;
            // Same on-schedule phase lock used by production after the hardware flip.
            if(deadline && (flip>deadline?flip-deadline:deadline-flip)<=5000000ull)deadline=flip;
        }
        uint64_t duration=flip-begin;
        uint64_t expected=(uint64_t)interval*3000000000ull;
        assert(duration==expected);
    }
    puts("PASS: UI/loading/3D draw counts preserve requested60/30/20/15fps intervals1/2/3/4");
    //45ms of work missed a30fps target: add no sleep, then anchor the next target
    // to the actual50ms hardware flip rather than a stale33ms target.
    uint64_t start=1000000000ull,now=start+45000000ull;
    uint64_t deadline=pace_next_deadline_ns(2,start,start,now);
    assert(deadline==now && pace_sleep_remaining_ns(deadline,now)==0);
    uint64_t late_flip=vsync_at_or_after(now);
    assert(late_flip==start+50000000ull);
    uint64_t next=pace_next_deadline_ns(2,deadline,late_flip,late_flip+1000000ull);
    assert(next==late_flip+33333333ull);
    assert(vsync_at_or_after(late_flip+1000000ull+pace_sleep_remaining_ns(next,late_flip+1000000ull))==start+83333333ull);
    // A long stall has no accumulated deadline debt and no extra soft wait.
    now=start+500000000ull;
    deadline=pace_next_deadline_ns(2,start+33333333ull,start,now);
    assert(deadline==now && pace_sleep_remaining_ns(deadline,now)==0);
    puts("PASS: slow frames add no extra sleep and next frame has no catch-up/debt");
    return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-present-cadence-') as tmp:
    c=Path(tmp)/'test.c';exe=Path(tmp)/'test';c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
