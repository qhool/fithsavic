---
speech_timing:
  default:
    syllable_duration_ticks: 300
    word_gap_ticks: 24
    line_gap_ticks: 180
    speaker_change_gap_ticks: 420
    whistle_offset_ticks: 12
speakers:
  S1:
    path: examples/speakers/sample_dialogue_s1_elder.json
  S2:
    path: examples/speakers/sample_dialogue_s2_child.json
---
S1: k'''' = q'' k'' = < [[.">]]
S2: < k<' [[?0]]

S1: = q'' k'' = [[."]]
S1: <'' q'' = < [[.]]
S1: >' q'' = [[.]]
S1: < q>'' [[.]]
S1: <'' q'' = < [[.]]

S2: q'' <'' q'' = > [[?0]]

S1: >'' q'' = > [[.]]
S1: = q'' k'' [[.]]
S1: <'' q'' = < [[.]]
S1: < q>'' [[.]]

S2: < k<' [[?+]]

S1: >'' q'' = > [[.]]
S1: = q'' k'' [[.]]
S1: <'' q'' = < [[.]]
S1: < q>'' [[.]]

S2: q'' <'' q'' = < [[?0]]

S1: <'' q'' = < [[.]]
S1: = q'' k'' [[.]]
S1: >'' q'' = > [[.]]
S1: <'' q'' = < [[.^]]
