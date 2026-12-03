# Rows: R G B id name. Ids up to 90 are things, the rest stuff.
_COCO_ROWS = """
220 20 60 1 person
119 11 32 2 bicycle
0 0 142 3 car
0 0 230 4 motorcycle
106 0 228 5 airplane
0 60 100 6 bus
0 80 100 7 train
0 0 70 8 truck
0 0 192 9 boat
250 170 30 10 traffic light
100 170 30 11 fire hydrant
220 220 0 13 stop sign
175 116 175 14 parking meter
250 0 30 15 bench
165 42 42 16 bird
255 77 255 17 cat
0 226 252 18 dog
182 182 255 19 horse
0 82 0 20 sheep
120 166 157 21 cow
110 76 0 22 elephant
174 57 255 23 bear
199 100 0 24 zebra
72 0 118 25 giraffe
255 179 240 27 backpack
0 125 92 28 umbrella
209 0 151 31 handbag
188 208 182 32 tie
0 220 176 33 suitcase
255 99 164 34 frisbee
92 0 73 35 skis
133 129 255 36 snowboard
78 180 255 37 sports ball
0 228 0 38 kite
174 255 243 39 baseball bat
45 89 255 40 baseball glove
134 134 103 41 skateboard
145 148 174 42 surfboard
255 208 186 43 tennis racket
197 226 255 44 bottle
171 134 1 46 wine glass
109 63 54 47 cup
207 138 255 48 fork
151 0 95 49 knife
9 80 61 50 spoon
84 105 51 51 bowl
74 65 105 52 banana
166 196 102 53 apple
208 195 210 54 sandwich
255 109 65 55 orange
0 143 149 56 broccoli
179 0 194 57 carrot
209 99 106 58 hot dog
5 121 0 59 pizza
227 255 205 60 donut
147 186 208 61 cake
153 69 1 62 chair
3 95 161 63 couch
163 255 0 64 potted plant
119 0 170 65 bed
0 182 199 67 dining table
0 165 120 70 toilet
183 130 88 72 tv
95 32 0 73 laptop
130 114 135 74 mouse
110 129 133 75 remote
166 74 118 76 keyboard
219 142 185 77 cell phone
79 210 114 78 microwave
178 90 62 79 oven
65 70 15 80 toaster
127 167 115 81 sink
59 105 106 82 refrigerator
142 108 45 84 book
196 172 0 85 clock
95 54 80 86 vase
128 76 255 87 scissors
201 57 1 88 teddy bear
246 0 122 89 hair drier
191 162 208 90 toothbrush
255 255 128 92 banner
147 211 203 93 blanket
150 100 100 95 bridge
168 171 172 100 cardboard
146 112 198 107 counter
210 170 100 109 curtain
92 136 89 112 door-stuff
218 88 184 118 floor-wood
241 129 0 119 flower
217 17 255 122 fruit
124 74 181 125 gravel
70 70 70 128 house
255 228 255 130 light
154 208 0 133 mirror-stuff
193 0 92 138 net
76 91 113 141 pillow
255 180 195 144 platform
106 154 176 145 playingfield
230 150 140 147 railroad
60 143 255 148 river
128 64 128 149 road
92 82 55 151 roof
254 212 124 154 sand
73 77 174 155 sea
255 160 98 156 shelf
255 255 255 159 snow
104 84 109 161 stairs
169 164 131 166 tent
225 199 255 168 towel
137 54 74 171 wall-brick
135 158 223 175 wall-stone
7 246 231 176 wall-tile
107 255 200 177 wall-wood
58 41 149 178 water-other
183 121 142 180 window-blind
255 73 97 181 window-other
107 142 35 184 tree-merged
190 153 153 185 fence-merged
146 139 141 186 ceiling-merged
70 130 180 187 sky-other-merged
134 199 156 188 cabinet-merged
209 226 140 189 table-merged
96 36 108 190 floor-other-merged
96 96 96 191 pavement-merged
64 170 64 192 mountain-merged
152 251 152 193 grass-merged
208 229 228 194 dirt-merged
206 186 171 195 paper-merged
152 161 64 196 food-other-merged
116 112 0 197 building-other-merged
0 114 143 198 rock-merged
102 102 156 199 wall-other-merged
250 141 255 200 rug-merged
"""
COCO_CATEGORIES = [
    {"color": [int(r), int(g), int(b)], "isthing": int(int(i) <= 90), "id": int(i), "name": name}
    for r, g, b, i, name in (row.split(" ", 4) for row in _COCO_ROWS.strip().split("\n"))
]

_SIDED_KEYPOINTS = ["eye", "ear", "shoulder", "elbow", "wrist", "hip", "knee", "ankle"]
COCO_PERSON_KEYPOINT_FLIP_MAP = tuple((f"left_{k}", f"right_{k}") for k in _SIDED_KEYPOINTS)
COCO_PERSON_KEYPOINT_NAMES = ("nose",) + sum(COCO_PERSON_KEYPOINT_FLIP_MAP, ())

# (keypoint, keypoint, RGB color of the line drawn between them)
KEYPOINT_CONNECTION_RULES = [
    ("left_ear", "left_eye", (102, 204, 255)),
    ("right_ear", "right_eye", (51, 153, 255)),
    ("left_eye", "nose", (102, 0, 204)),
    ("nose", "right_eye", (51, 102, 255)),
    ("left_shoulder", "right_shoulder", (255, 128, 0)),
    ("left_shoulder", "left_elbow", (153, 255, 204)),
    ("right_shoulder", "right_elbow", (128, 229, 255)),
    ("left_elbow", "left_wrist", (153, 255, 153)),
    ("right_elbow", "right_wrist", (102, 255, 224)),
    ("left_hip", "right_hip", (255, 102, 0)),
    ("left_hip", "left_knee", (255, 255, 77)),
    ("right_hip", "right_knee", (153, 255, 204)),
    ("left_knee", "left_ankle", (191, 255, 128)),
    ("right_knee", "right_ankle", (255, 195, 77)),
]

# Rows: R G B id name, in trainId order. trainIds from 11 on are things.
_CITYSCAPES_ROWS = """
128 64 128 7 road
244 35 232 8 sidewalk
70 70 70 11 building
102 102 156 12 wall
190 153 153 13 fence
153 153 153 17 pole
250 170 30 19 traffic light
220 220 0 20 traffic sign
107 142 35 21 vegetation
152 251 152 22 terrain
70 130 180 23 sky
220 20 60 24 person
255 0 0 25 rider
0 0 142 26 car
0 0 70 27 truck
0 60 100 28 bus
0 80 100 31 train
0 0 230 32 motorcycle
119 11 32 33 bicycle
"""
CITYSCAPES_CATEGORIES = [
    {
        "color": (int(r), int(g), int(b)),
        "isthing": int(train_id >= 11),
        "id": int(i),
        "trainId": train_id,
        "name": name,
    }
    for train_id, (r, g, b, i, name) in enumerate(
        row.split(" ", 4) for row in _CITYSCAPES_ROWS.strip().split("\n")
    )
]

# One class per line; "window " keeps its trailing space.
ADE20K_SEM_SEG_CATEGORIES = """
wall
building
sky
floor
tree
ceiling
road, route
bed
window 
grass
cabinet
sidewalk, pavement
person
earth, ground
door
table
mountain, mount
plant
curtain
chair
car
water
painting, picture
sofa
shelf
house
sea
mirror
rug
field
armchair
seat
fence
desk
rock, stone
wardrobe, closet, press
lamp
tub
rail
cushion
base, pedestal, stand
box
column, pillar
signboard, sign
chest of drawers, chest, bureau, dresser
counter
sand
sink
skyscraper
fireplace
refrigerator, icebox
grandstand, covered stand
path
stairs
runway
case, display case, showcase, vitrine
pool table, billiard table, snooker table
pillow
screen door, screen
stairway, staircase
river
bridge, span
bookcase
blind, screen
coffee table
toilet, can, commode, crapper, pot, potty, stool, throne
flower
book
hill
bench
countertop
stove
palm, palm tree
kitchen island
computer
swivel chair
boat
bar
arcade machine
hovel, hut, hutch, shack, shanty
bus
towel
light
truck
tower
chandelier
awning, sunshade, sunblind
street lamp
booth
tv
plane
dirt track
clothes
pole
land, ground, soil
bannister, banister, balustrade, balusters, handrail
escalator, moving staircase, moving stairway
ottoman, pouf, pouffe, puff, hassock
bottle
buffet, counter, sideboard
poster, posting, placard, notice, bill, card
stage
van
ship
fountain
conveyer belt, conveyor belt, conveyer, conveyor, transporter
canopy
washer, automatic washer, washing machine
plaything, toy
pool
stool
barrel, cask
basket, handbasket
falls
tent
bag
minibike, motorbike
cradle
oven
ball
food, solid food
step, stair
tank, storage tank
trade name
microwave
pot
animal
bicycle
lake
dishwasher
screen
blanket, cover
sculpture
hood, exhaust hood
sconce
vase
traffic light
tray
trash can
fan
pier
crt screen
plate
monitor
bulletin board
shower
radiator
glass, drinking glass
clock
flag
"""[1:-1].split("\n")


def _get_coco_instances_meta():
    things = [k for k in COCO_CATEGORIES if k["isthing"]]
    assert len(things) == 80, len(things)
    return {
        "thing_dataset_id_to_contiguous_id": {k["id"]: i for i, k in enumerate(things)},
        "thing_classes": [k["name"] for k in things],
        "thing_colors": [k["color"] for k in things],
    }


def _get_coco_panoptic_separated_meta():
    stuff = [k for k in COCO_CATEGORIES if not k["isthing"]]
    assert len(stuff) == 53, len(stuff)
    # Contiguous id 0 stands for all things, which the semantic annotations label 0.
    ids = {k["id"]: i + 1 for i, k in enumerate(stuff)}
    ids[0] = 0
    return {
        "stuff_dataset_id_to_contiguous_id": ids,
        "stuff_classes": ["things"]
        + [k["name"].replace("-other", "").replace("-merged", "") for k in stuff],
        "stuff_colors": [[82, 18, 128]] + [k["color"] for k in stuff],
        **_get_coco_instances_meta(),
    }


def _get_coco_panoptic_standard_meta():
    # Things and stuff share one contiguous id space and one list of names and colors.
    meta = {"thing_dataset_id_to_contiguous_id": {}, "stuff_dataset_id_to_contiguous_id": {}}
    for kind in ("thing", "stuff"):
        meta[kind + "_classes"] = [k["name"] for k in COCO_CATEGORIES]
        meta[kind + "_colors"] = [k["color"] for k in COCO_CATEGORIES]
    for i, cat in enumerate(COCO_CATEGORIES):
        kind = "thing" if cat["isthing"] else "stuff"
        meta[kind + "_dataset_id_to_contiguous_id"][cat["id"]] = i
    return meta


def _get_builtin_metadata(dataset_name):
    if dataset_name == "coco":
        return _get_coco_instances_meta()
    if dataset_name == "coco_panoptic_separated":
        return _get_coco_panoptic_separated_meta()
    if dataset_name == "coco_panoptic_standard":
        return _get_coco_panoptic_standard_meta()
    if dataset_name == "coco_person":
        return {
            "thing_classes": ["person"],
            "keypoint_names": COCO_PERSON_KEYPOINT_NAMES,
            "keypoint_flip_map": COCO_PERSON_KEYPOINT_FLIP_MAP,
            "keypoint_connection_rules": KEYPOINT_CONNECTION_RULES,
        }
    if dataset_name == "cityscapes":
        stuff_classes = [k["name"] for k in CITYSCAPES_CATEGORIES]
        return {"thing_classes": stuff_classes[11:], "stuff_classes": stuff_classes}
    raise KeyError("No built-in metadata for dataset {}".format(dataset_name))
