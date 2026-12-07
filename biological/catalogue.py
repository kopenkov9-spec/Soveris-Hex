"""Research registry: discovered sources are not automatically training examples."""
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from .sources import DATA,OPENER

SOURCES=[
 ('flybody','fly','https://github.com/TuragaLab/flybody','https://api.github.com/repos/TuragaLab/flybody','Reference only. Simulator/model outputs are not measured animals.'),
 ('flygym','fly','https://github.com/NeLy-EPFL/flygym','https://api.github.com/repos/NeLy-EPFL/flygym','Reference only; external simulator is not installed.'),
 ('neuromechfly','fly','https://github.com/NeLy-EPFL/NeuroMechFly','https://api.github.com/repos/NeLy-EPFL/NeuroMechFly','Imported: pinned 3-individual walking pose estimates, Apache-2.0 repository license.'),
 ('deepfly3d','fly','https://pmc.ncbi.nlm.nih.gov/articles/PMC6828327/','https://api.github.com/repos/NeLy-EPFL/DeepFly3D','Method and skeleton naming reference; detector probabilities absent in supplied poses.'),
 ('spider_autotomy','spider','https://doi.org/10.6084/m9.figshare.28229174.v3','https://api.figshare.com/v2/articles/28229174/versions/3','871 MB archive; API license is null. Not imported; article CC BY does not establish dataset license.'),
 ('spider_gait_code','spider','https://github.com/amadorkane/Gait-space-clusterer-for-multilegged-locomotion','https://api.github.com/repos/amadorkane/Gait-space-clusterer-for-multilegged-locomotion','Analysis code is not itself an animal trajectory.'),
 ('spider_takeoff','spider','https://doi.org/10.6078/D18D99','dryad:10.6078/D18D99','Leg angles, effective leg lengths and takeoff measurements; awaiting schema adapter.'),
 ('peacock_jump','spider','https://doi.org/10.5061/dryad.hdr7sqvsp','dryad:10.5061/dryad.hdr7sqvsp','65 jump summary rows; not full joint trajectories. Not used for imitation.'),
 ('trajectories','unverified','https://doi.org/10.7910/DVN/BBNPYX','https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/BBNPYX','Endpoint returned 403 during review; species, schema and license unverified.'),
 ('stick_torques','stick_insect','https://doi.org/10.5061/dryad.md17d','dryad:10.5061/dryad.md17d','Mean stance-normalized time courses per individual: angles, measured forces, derived torque/power. Not full gait recordings.'),
 ('cockroach_coordination','cockroach','https://doi.org/10.5061/dryad.4vk610r','dryad:10.5061/dryad.4vk610r','Candidate for coordination; schema not imported.'),
 ('ant_backwards','ant','https://doi.org/10.5061/dryad.7k82t','dryad:10.5061/dryad.7k82t','Candidate backward locomotion; schema not imported.'),
 ('ant_uneven','ant','https://doi.org/10.6075/J0RR1WM2','dryad:10.6075/J0RR1WM2','Candidate uneven terrain limb tracking; schema not imported.'),
]


def discover(online=False):
    def entry(item):
        key,species,url,api,note=item
        row=dict(id=key,species=species,url=url,note=note,status='reference_only',license='unverified')
        if online:
            if api.startswith('dryad:'):api='https://datadryad.org/api/v2/datasets/'+quote('doi:'+api[6:],safe='')
            try:
                with OPENER.open(api,timeout=15) as f:raw=f.read(1024*1024+1)
                if len(raw)>1024*1024:raise ValueError('Metadata too large')
                data=json.loads(raw);folder=DATA/'catalogue';folder.mkdir(parents=True,exist_ok=True)
                (folder/(key+'.json')).write_text(json.dumps(data,indent=2),encoding='utf-8')
                row['license']=data.get('license','not supplied');row['status']='metadata_checked'
                row['metadata_path']='catalogue/'+key+'.json'
            except Exception as exc:row['status']='unavailable';row['error']=str(exc)
        return row
    rows=list(ThreadPoolExecutor(max_workers=4).map(entry,SOURCES)) if online else [entry(x) for x in SOURCES]
    DATA.mkdir(parents=True,exist_ok=True)
    (DATA/'catalogue.json').write_text(json.dumps(dict(sources=rows,uncovered_species=['mantis','beetle'],
        policy='Only pinned imported records with a verified usable license enter training. Unknown fields stay unknown.'),indent=2),encoding='utf-8')
    return rows
