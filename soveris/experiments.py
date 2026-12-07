"""Reproducible, bounded simulation experiments; reports include failures and limitations."""
import json
import platform
import sys
import time
import tracemalloc
from pathlib import Path
import numpy as np
from .audit import ROOT,ARCHIVE,digest


def write(path,data):
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')


def experiment_suite(output,seeds=(11,29,71),playground_steps=500,hexapod_steps=200):
    from .playground import run_playground
    from .hexapod_adapter import HexapodSession
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    report={'environment':{'python':sys.version,'platform':platform.platform(),'numpy':np.__version__},
            'protocol':{'seeds':list(seeds),'playground_steps':playground_steps,'hexapod_steps':hexapod_steps,
                        'dt':.02,'training':False,'resource_load_input':0.,'original_weights_sha256':digest(ARCHIVE/'latest.npz')},
            'playground':[],'hexapod':[]}
    variants=('full','zero','random','shuffle','isolated','no_memory','no_recurrence','no_temporal','partial','monolithic','algorithmic','adaptation')
    for variant in variants:
        for seed in seeds:
            started=time.perf_counter();row=run_playground(seed,variant,playground_steps)
            row['wall_seconds']=time.perf_counter()-started;report['playground'].append(row)
            print(f"playground {variant:14} seed={seed} distance={row['distance']:.3f} success={row['success']}",flush=True)
            write(output/'experiments.json',report)
    observations=[]
    for variant in ('motor','colony','peripheral','full','partial','unknown','sensor_loss','changed_body'):
        for seed in seeds:
            session=HexapodSession(seed=seed,level=3 if variant=='unknown' else 1,variant=variant)
            try:
                for tick in range(hexapod_steps):
                    alive=session.tick()
                    if tick%10==0 and session.last_obs is not None:observations.append(session.last_obs.copy())
                    if not alive:break
                row=session.metrics();report['hexapod'].append(row)
                print(f"hexapod {variant:14} seed={seed} progress={row['progress_m']:.3f} falls={row['falls']} stop={row['stop_reason']}",flush=True)
                write(output/'experiments.json',report)
                write(output/f'trajectory_{variant}_{seed}.json',session.log)
            finally:session.close()
    if observations:
        np.savez_compressed(output/'sensor_corpus.npz',observations=np.array(observations,np.float32))
        report['motor_quantization']=motor_quantization(np.array(observations),output)
    from .playground import matched_controls
    report['matched_architectural_controls']=[matched_controls(seed,playground_steps) for seed in seeds]
    report['memory']=memory_measurement()
    write(output/'experiments.json',report)
    make_report(report,output)
    return report


def motor_quantization(observations,output):
    import hexapod as h
    with np.load(ARCHIVE/'latest.npz',allow_pickle=False) as f:w=f['weights'].copy()
    reference=np.array([h.policy(x,w,full=True,navigation=True) for x in observations])
    result={}
    for kind in ('fp32','fp16','int8','int4'):
        if kind=='fp32':restored=w;stored=w
        elif kind=='fp16':stored=w.astype(np.float16);restored=stored.astype(np.float32)
        else:
            level=127 if kind=='int8' else 7
            scale=max(float(np.max(abs(w))),1e-12)/level
            stored=np.clip(np.round(w/scale),-level,level).astype(np.int8);restored=stored.astype(np.float32)*scale
        actual=np.array([h.policy(x,restored,full=True,navigation=True) for x in observations])
        delta=abs(reference-actual)
        result[kind]={'raw_coefficient_bytes':stored.nbytes if kind!='int4' else int(np.ceil(w.size/2))+4,
                      'mean_action_error':float(delta.mean()),'max_action_error':float(delta.max()),
                      'observations':len(observations),'physical_rollout_validated':False}
        if kind=='fp16':np.savez_compressed(Path(output)/'motor_fp16_experimental.npz',weights=stored,source_sha256=digest(ARCHIVE/'latest.npz'))
    return result


def memory_measurement():
    from .runtime import Colony
    from .hexapod_adapter import sensory_spec,intent_spec
    from .neural import Network
    tracemalloc.start();c=Colony()
    for _ in range(10):c.publish('sensor',np.ones(17));c.step()
    current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    sensor=Network(sensory_spec());groups={}
    for a in c.agents.values():
        groups.setdefault(a.net.spec['group'],0);groups[a.net.spec['group']]+=4*a.net.parameters
    return {'coefficient_bytes_by_group':groups,'sensory_coefficients_fp32_bytes':4*sensor.parameters,
            'reception_coefficients_fp32_bytes':4*c.reception.parameters,'intent_coefficients_fp32_bytes':4*Network(intent_spec()).parameters,
            'motor_fp32_bytes':998484,'colony_numpy_buffers_bytes':c.metrics()['allocated_numeric_bytes'],
            'python_colony_traced_current_bytes':current,'python_colony_traced_peak_bytes':peak,
            'new_runtime_source_bytes':sum(p.stat().st_size for p in (ROOT/'soveris').glob('*.py')),
            'agent_json_files_bytes':sum(p.stat().st_size for p in (ROOT/'soveris'/'agents').glob('*.json')),
            'camera_rgb_pair_bytes':64*40*3*2,
            'scope':'tracemalloc excludes native physics, renderer allocations, interpreter and some NumPy/native allocations; not ESP32 RAM'}


def make_report(report,output):
    lines=['# SOVERIS — измерени резултати','',
           'Фиксирани аналитични тегла; запазен оригинален моторен модел. Това е ограничен инженерен експеримент, не доказателство за обща или възникваща интелигентност.','',
           '## Playground','', '| Режим | Seed | Крайно разстояние | Контактни тактове | Успех |','|---|---:|---:|---:|---|']
    for r in report['playground']:lines.append(f"| {r['variant']} | {r['seed']} | {r['distance']:.3f} | {r['collision_ticks']} | {r['success']} |")
    lines+=['','## Съвместна работа с хексапода','', '| Режим | Seed | Напредък, m | Падания | Цели | ms/такт |','|---|---:|---:|---:|---:|---:|']
    for r in report['hexapod']:lines.append(f"| {r['variant']} | {r['seed']} | {r['progress_m']:.3f} | {r['falls']} | {r['goals']} | {r['mean_step_ms']:.2f} |")
    lines+=['','## Контрол с еднакъв невронен бюджет','', '| Seed | Коефициенти във всяка архитектура | Максимална разлика в действието | Колония, ms | Един граф, ms |','|---|---:|---:|---:|---:|']
    for r in report.get('matched_architectural_controls',[]):
        lines.append(f"| {r['seed']} | {r['colony_parameters']} | {r['max_action_difference']:.8f} | {r['colony_dispatch_ms']:.1f} | {r['monolithic_dispatch_ms']:.1f} |")
    lines+=['','При изравнени уравнения, входове и логически активации действията са идентични. Единният граф има значително по-нисък Python dispatch разход. Този контрол не подкрепя твърдение за нова възникваща способност само от разделянето на графа.','',
            '## Кратък физически резултат','']
    for name in ('motor','full'):
        rows=[r for r in report['hexapod'] if r['variant']==name]
        if rows:lines.append(f"- {name}: среден напредък {np.mean([r['progress_m'] for r in rows]):.4f} m; среден такт {np.mean([r['mean_step_ms'] for r in rows]):.2f} ms; {sum(r['goals'] for r in rows)} достигнати цели в тези кратки опити.")
    duration=report['protocol']['hexapod_steps']*report['protocol']['dt']
    lines+=['',f'Един физически опит е до {duration:g} s симулирано време при текущия протокол. По-голям среден напредък не е статистическо доказателство за надеждна навигация. Целевият реалновремеви такт е 20 ms; пълната система в това измерване е по-бавна.']
    lines+=['','## Ограничения на изводите','',
            '- Кратки изпитания с три начални състояния; липсата на падане не доказва безопасност или надеждно самоизправяне.',
            '- Monolithic е сплескан граф със същите когнитивни коефициенти, без комуникационните затихвания и с еднаква честота на модулите. Изчислителните бюджети не са напълно изравнени; не е валидно доказателство за превъзходство на децентрализацията.',
            '- Задачите със скрит механизъм не се считат за решени, ако няма измерено задействане на превключвателя. Няма универсално причинно откриване.',
            '- Енергията е механична горна оценка, температурата е некалибриран модел. Няма хардуерни измервания.',
            '- Реални скорости на микроконтролер, firmware, INT4 kernels, универсален трансфер към второ физическо тяло и доказателство за emergent intelligence не са реализирани.',
            '- Новата колония управлява три съществуващи навигационни канала. Скокът и самоизправянето остават съществуващи моторни механизми; няма доказан нов интерфейс за надеждното им извикване.',
            '- Физическите опити ползват еднакви seeds и моторни настройки, освен умишлените unknown/changed_body интервенции. Няма телепортиране за спасяване на неуспешен опит.','']
    (Path(output)/'REPORT_BG.md').write_text('\n'.join(lines),encoding='utf-8')
