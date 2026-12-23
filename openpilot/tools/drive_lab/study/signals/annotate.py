from pathlib import Path
import json
labels={}
def add(label,values):
 for i in values:labels[f'S{i:02d}']=label
add('red',[1,4,8,10,17,24,26,28,29,30,31])
add('green',[3,6,7,11,12,16,18,22,27,32])
add('uncertain',[9,15,23,25])
add('other',[2,5,13,14,19,20,21])
assert len(labels)==32
with Path('labels.json').open('x')as out:json.dump(labels,out,indent=2,sort_keys=True);out.write('\n')
notes=[
 'Red above the crosswalk. The signal color is outside the narrow views. A cyclist is clearing the crossing.',
 'Parked vehicles along the street. No clear controlling signal.',
 'Green above traffic. A braking vehicle and an unloading truck restrict progress.',
 'Red beyond the bus and traffic queue. Both lane choice and the queue could affect the stop.',
 'Marked pedestrian crossing. No confirmed governing light.',
 'A near green at the start of the clip and another green in the distance.',
 'Green at the intersection with a turning bus and a lead vehicle.',
 'Red on the gantry above the queue. A car cuts into the lane from the right.',
 'A bus blocks the view of the signal.',
 'The closer signal turns red. Farther signals remain green.',
 'Green lights ahead, with traffic already moving.',
 'Green over the intersection. The color lies outside the narrow views.',
 'Residential street with an approaching truck. No clear signal.',
 'Stop sign and cross traffic. Excluded from the red-light subset.',
 'Green changes to yellow during the input interval.',
 'Green signals in the source image, above the narrow crop.',
 'Overhead red and a vehicle merging into the lane.',
 'Green at the nearer intersection with another light farther away.',
 'A pickup passes a truck on a residential street.',
 'Low-speed street with parking and bollards. No clear signal.',
 'Residential road with speed markings. No confirmed signal.',
 'Green across a gently bending approach.',
 'A small distant light near the hill crest. Its relevance is uncertain.',
 'Red at the bridge intersection with a queue. Narrow crop misses the signal color.',
 'Bus lights are visible. The signal is obscured.',
 'Red traffic lights and cross traffic. A pedestrian enters the crosswalk.',
 'Green on the wide boulevard. The lead car is already moving.',
 'Horizontal red lights over a vehicle and motorcycle ahead.',
 'Red beyond the bus. Pedestrians and the stopped bus complicate the scene.',
 'Red at the far intersection. A person is walking into the street. The color is outside the narrow views.',
 'Red above a bicycle crossing. The color is outside the narrow views.',
 'A green light is visible over the approach. A sedan leads through the crossing.'
]
Path('notes.json').write_text(json.dumps({f'S{i:02d}':note for i,note in enumerate(notes,1)},indent=2)+'\n')
