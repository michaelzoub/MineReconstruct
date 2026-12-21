"""Local sample rooms, independent of any task manifest or model."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'env'))
from mine_reconstruct.world import VoxelWorld
from mine_reconstruct.config import BuildBounds
from mine_reconstruct.renderer import EvaluationSceneRenderer, RenderShotSpec
from mine_reconstruct.verifier import verify_deterministic

def shell(h,floor,wall,roof):
    global w,f,b
    w=VoxelWorld(BuildBounds(max_x=18,max_y=h,max_z=16),max_blocks=6000)
    f,b=w.fill,w.set_block
    f(0,0,0,18,0,16,floor)
    for z in [0,16]: f(0,1,z,18,h-1,z,wall)
    for x in [0,18]: f(x,1,0,x,h-1,16,wall)
    f(0,h,0,18,h,16,roof)

def plant(x,z,leaf='oak_leaves',pot='terracotta'):
    b(x,1,z,pot)
    b(x,2,z,'spruce_fence')
    f(x-1,3,z,x+1,3,z,leaf)
    f(x,3,z-1,x,3,z+1,leaf)
    b(x,4,z,leaf)

def pendant(x,y,z,h):
    f(x,y+1,z,x,h-1,z,'chain[axis=y]')
    b(x,y,z,'lantern[hanging=true]')

def tea():
    dark='stripped_dark_oak_log'
    shell(8,'spruce_planks','smooth_sandstone','birch_planks')
    for z in [1,5,10,15]:
        f(1,7,z,17,7,z,dark)
        for x in [1,17]:f(x,1,z,x,7,z,dark)
    for x in [1,5,9,13,17]:
        f(x,1,0,x,7,0,dark)
        f(x,7,1,x,7,15,dark)
    for x in [0,18]:
        f(x,2,1,x,6,15,'white_stained_glass')
        for y in [1,4,6]:f(x,y,1,x,y,15,'spruce_planks')
    for x in [2,14]:
        f(x,1,0,x+2,6,0,'white_stained_glass')
        for y in [1,4,6]:f(x,y,0,x+2,y,0,'spruce_planks')
    f(5,1,1,13,1,2,'dark_oak_planks')
    f(6,2,0,12,6,0,'white_terracotta')
    for i,row in enumerate(['..rrr..','.rrrrr.','.rrrrr.','gggrrgg','ddgggdd']):
        for j,c in enumerate(row):
            b(j+6,6-i,0,dict(r='red_terracotta',g='green_terracotta',d='cyan_terracotta').get(c,'smooth_sandstone'))
    for x in [5,13]:f(x,2,1,x,6,1,dark)
    b(7,2,2,'potted_bamboo')
    b(11,2,2,'decorated_pot')
    for x in [2,7,12]:
        for z in [4,9]:
            f(x,0,z,x+4,0,z+3,'bamboo_mosaic')
            f(x,0,z+4,x+4,0,z+4,'stripped_spruce_wood')
    for x in [6,12]:
        for z in [7,9]:b(x,1,z,'dark_oak_fence')
    f(6,2,7,12,2,9,'dark_oak_slab')
    for x in [7,11]:
        b(x,2,8,'dark_oak_slab[type=top]')
        b(x,3,8,'flower_pot')
    for x in [7,10]:
        for z in [5,11]:f(x,1,z,x+1,1,z,'green_carpet')
    for x in [5,13]:f(x,1,8,x,1,9,'green_carpet')
    for x in [4,14]:
        for z in [5,11]:pendant(x,5,z,8)
    plant(3,2,'azalea_leaves')
    plant(15,2,'cherry_leaves')
    return 8,(8.4,4.2,15.7),(9.5,2.7,4), (2.1,4.3,12.4),(10,2.3,5)

def lounge():
    shell(9,'smooth_quartz','white_terracotta','stripped_oak_wood')
    for z in [1,5,9,13]:
        f(1,8,z,17,8,z,'dark_oak_planks')
    for x in [0,18]:
        f(x,1,1,x,7,15,'light_blue_stained_glass')
        for z in [1,5,9,13,15]: f(x,1,z,x,8,z,'black_concrete')
        f(x,6,1,x,6,15,'black_concrete')
    for x in [1,2,3,4,14,15,16,17]:
        f(x,1,0,x,8,0,'stripped_spruce_log')
    f(5,2,0,13,7,0,'smooth_quartz')
    for i,row in enumerate(['...yy....','..yyyy...','..yyyy.gg','rr.yy.ggg','rrr..gggg','rrrrggggg']):
        for j,c in enumerate(row):
            if c!='.':b(j+5,7-i,0,dict(y='yellow_terracotta',r='terracotta',g='cyan_terracotta')[c])
    f(4,1,1,14,1,2,'dark_oak_planks')
    for x in [4,6,12,14]:b(x,2,2,'potted_fern' if x in [4,14] else 'lantern')
    for i,c in enumerate(['cyan_wool','smooth_sandstone','white_wool']):
        f(3+i,0,4+i,15-i,0,13-i,c)
    for x in [4,13]:
        f(x,1,5,x+1,1,11,'orange_wool')
        u=4 if x==4 else 14
        f(u,2,5,u,2,11,'orange_wool')
        for z in [5,11]:f(x,2,z,x+1,2,z,'terracotta')
        for z in [6,10]:b(u,2,z,'yellow_wool')
    f(8,1,7,10,1,9,'stripped_spruce_wood')
    f(7,2,7,11,2,9,'oak_slab')
    for z in [7,9]:
        f(9,7,z,9,8,z,'chain[axis=y]')
        b(9,6,z,'ochre_froglight')
        for dx,dz in [(1,0),(-1,0),(0,1),(0,-1)]: b(9+dx,6,z+dz,'cut_copper_slab[type=top]')
    plant(2,3);plant(16,3)
    return 9,(13.4,4.4,15.65),(8.1,2.9,5),(2,4,12.5),(11,2.6,5)

def library():
    shell(13,'polished_andesite','bookshelf','dark_oak_planks')
    for z in [1,5,10,15]:
        for x,d in [(1,1),(17,-1)]:
            f(x,1,z,x,10,z,'deepslate_bricks')
            for y in [1,2,6,9]:b(x+d,y,z,'polished_deepslate')
            for k in range(1,5): b(x+d*k,8+k,z,'deepslate_bricks')
        f(5,12,z,13,12,z,'deepslate_bricks')
    for x in [0,18]:
        for y in [1,6,10]:f(x,y,1,x,y,15,'dark_oak_planks')
    for x in [3,5,13,15]:f(x,1,0,x,12,0,'polished_deepslate')
    for x in range(5,14):
        height=11-abs(x-9)
        f(x,1,0,x,height,0,'deepslate_bricks')
        if 5<x<13:
            for y in range(3,height):
                b(x,y,0,'sea_lantern' if (x==9 and y in [6,7,8]) or (y==7 and x in [8,10]) else
                  'cyan_stained_glass' if (x+y)%2 else 'light_blue_stained_glass')
    for x in [7,11]:f(x,3,0,x,7,0,'warped_planks')
    for x in [2,15]:
        f(x,5,1,x+1,5,15,'dark_oak_planks')
        rail=3 if x==2 else 15
        f(rail,6,1,rail,6,15,'dark_oak_fence')
        f(rail,6,14,rail,6,14,'air')
        u=4 if rail==3 else 14
        f(u,1,14,u,4,14,'dark_oak_planks')
        f(u,5,14,u,5,14,'dark_oak_planks')
        f(u,1,13,u,5,13,'ladder[facing=north]')
    for x in [4,14]:
        for z in [4,8,12]:pendant(x,4,z,13)
    f(7,0,1,11,0,15,'yellow_terracotta')
    f(8,0,1,10,0,15,'cyan_wool')
    for x in [4,12]:
        for z in [4,9]:
            f(x,1,z,x+2,1,z+2,'spruce_planks')
            f(x,2,z,x+2,2,z+2,'dark_oak_slab[type=top]')
            b(x+1,3,z+1,'lantern')
            b(x+1,1,z+3,'spruce_stairs[facing=north]')
    for x in [6,12]:
        f(x,1,1,x,3,1,'chiseled_stone_bricks');b(x,4,1,'lantern')
    return 13,(9.5,3.5,15.8),(9.5,5.5,2),(5.6,7.8,14.1),(10,4,4)

if __name__=='__main__':
    for scene in (tea,lounge,library):
        if len(sys.argv)>1 and scene.__name__ not in sys.argv:continue
        h,eye,target,side,focus=scene()
        snap=w.freeze()
        folder=ROOT/scene.__name__
        folder.mkdir(exist_ok=True)
        snap.export_sponge_schem_v2(folder/'room.schem')
        check=verify_deterministic(snap)
        print(folder.name,snap.block_count,check.support_issues,check.navigability.spawn_valid,flush=True)
        shots=[RenderShotSpec('reference',eye,target,74),RenderShotSpec('alternate',side,focus,72),
               RenderShotSpec('cutaway',eye,target,preset='isometric',cutaway=True)]
        result=EvaluationSceneRenderer().render_shots(snap,shots,folder,width=1200,height=900,cutaway_y=4)
        print(result.errors[:2],flush=True)
