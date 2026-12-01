import json
import sqlite3
from types import SimpleNamespace as NS

import pytest

from cogniform import (CallableModel, DecisionWorkflow, FileSource, Interview, Judgment,
                       OpenAIModel, ProfileRegistry, SQLiteSource, WorkflowStep,
                       extract_records, import_demonstrations)


def queue_model(values):
    items = iter(values)
    return CallableModel(lambda system, user: json.dumps(next(items)))


def examples():
    return [
        {'facts': {'risk':'low', 'amount':10}, 'decision':'approve'},
        {'facts': {'risk':'low', 'amount':20}, 'decision':'approve'},
        {'facts': {'risk':'high', 'amount':10}, 'decision':'reject'},
        {'facts': {'risk':'high', 'amount':20}, 'decision':'reject'},
    ]


def test_review_first_record_extraction_and_provenance():
    model=queue_model([{'facts':{'risk':'low','amount':10},'decision':'approve',
                        'rationale':'recorded outcome','confidence':.9}])
    batch=extract_records([{'ticket':'A'}],model=model,feature_schema={'risk':{},'amount':{}},
                          allowed_decisions=['approve','reject'])
    assert batch.candidates[0].status=='pending'
    assert len(batch.candidates[0].provenance.content_sha256)==64
    with pytest.raises(ValueError): batch.learn()
    profile=batch.approve(0).learn(min_support=1)
    assert profile.metadata['ingestion']['approved']==1


def test_structured_import_is_also_review_first():
    batch=import_demonstrations(examples(),source_id='approved-export')
    assert len(batch.candidates)==4 and not batch.approved
    assert batch.approve_all().learn(min_support=1).root.support==4


def test_extraction_rejects_unapproved_decision():
    model=queue_model([{'facts':{},'decision':'invented','rationale':'','confidence':1}])
    with pytest.raises(ValueError):
        extract_records([{}],model=model,allowed_decisions=['approve'])


def test_file_sources(tmp_path):
    csv_path=tmp_path/'rows.csv';csv_path.write_text('x,y\n1,a\n2,b\n')
    jsonl=tmp_path/'rows.jsonl';jsonl.write_text('{"x":3}\n{"x":4}\n')
    assert len(list(FileSource([csv_path,jsonl]).records()))==4


def test_sqlite_source_is_read_only(tmp_path):
    db=tmp_path/'records.db'
    with sqlite3.connect(db) as cx:
        cx.execute('create table cases (risk text, decision text)')
        cx.execute('insert into cases values (?,?)',('low','approve'))
    assert list(SQLiteSource(db,table='cases').records())[0]['decision']=='approve'
    with pytest.raises(ValueError): SQLiteSource(db,table='cases;drop table cases')


def test_grounded_scenario_validation_and_review():
    profile=Judgment.learn(examples(),min_support=1)
    def reply(system,user):
        payload=json.loads(user);ref=payload['approved_examples'][0]['id']
        return json.dumps({'scenarios':[{'facts':{'risk':'low','amount':15},'decision':'approve',
            'rationale':'variation','purpose':'normal','grounded_in':[ref]}]})
    batch=profile.generate_cases(sources=examples(),model=CallableModel(reply),count=1)
    assert batch.scenarios[0].status=='pending' and not batch.scenarios[0].validation_errors
    report=batch.approve(0).evaluate(profile)
    assert report.total==1


def test_invalid_grounding_cannot_be_approved():
    profile=Judgment.learn(examples(),min_support=1)
    model=queue_model([{'scenarios':[{'facts':{'risk':'low'},'decision':'approve','rationale':'',
                                     'purpose':'edge','grounded_in':['made-up']}]}])
    batch=profile.generate_cases(sources=examples(),model=model,count=1)
    with pytest.raises(ValueError): batch.approve(0)


def test_adaptive_interview_to_review_batch():
    responses=[
        {'question':'When do you reject?','target_gap':'threshold','done':False},
        {'question':'','target_gap':'','done':True},
        {'examples':[{'facts':{'risk':'high'},'decision':'reject','rationale':'expert said so',
                      'confidence':.8}]},
    ]
    interview=Interview('procurement',queue_model(responses),feature_schema={'risk':{}},
                        allowed_decisions=['reject'])
    interview.run(lambda question:'When risk is high.')
    batch=interview.candidates()
    assert len(interview.turns)==1 and batch.candidates[0].status=='pending'


def test_gaps_feedback_retraining_and_registry(tmp_path):
    base=Judgment.learn(examples(),retain_examples=True,min_support=1)
    original_id=base.profile_id
    assert any(x['kind']=='low_rule_support' for x in base.find_gaps(min_examples=3))
    base.feedback({'risk':'medium','amount':15},'review','new exception')
    assert base.profile_id==original_id
    updated=base.retrain(min_support=1)
    assert updated.metadata['profile_version']=='2'
    assert updated.metadata['parent_profile_id']
    registry=ProfileRegistry(tmp_path/'profiles')
    registry.publish('risk',base);registry.publish('risk',updated)
    assert len(registry.versions('risk'))==2
    assert registry.load('risk',version='2').profile_id==updated.profile_id


def test_retraining_requires_baseline_when_not_retained():
    profile=Judgment.learn(examples()).feedback({'risk':'medium','amount':15},'review')
    with pytest.raises(ValueError): profile.retrain()
    assert profile.retrain(examples()).metadata['feedback_examples']==1


def test_multistep_workflow_and_fail_closed():
    first=Judgment.learn(examples(),min_support=1)
    second=Judgment.learn([
        {'facts':{'screen':'approve'},'decision':'continue'},
        {'facts':{'screen':'approve'},'decision':'continue'},
        {'facts':{'screen':'reject'},'decision':'stop'},
        {'facts':{'screen':'reject'},'decision':'stop'},
    ],min_support=1)
    flow=DecisionWorkflow([WorkflowStep('screen',first,select=['risk','amount']),
                           WorkflowStep('action',second,select=['screen'])])
    result=flow.run({'risk':'low','amount':15})
    assert result.completed and result.context['action']=='continue'
    stopped=flow.run({'risk':'unknown','amount':15})
    assert not stopped.completed and stopped.stopped_at=='screen'


def test_openai_responses_adapter():
    responses=NS(create=lambda **kwargs:NS(output_text='{"ok":true}'))
    model=OpenAIModel(NS(responses=responses),'test')
    assert model.complete('system','user')=='{"ok":true}'
    assert model.complete_json('system','user',{'type':'object'})=='{"ok":true}'


def test_profile_roundtrip_with_retained_examples(tmp_path):
    profile=Judgment.learn(examples(),retain_examples=True)
    path=tmp_path/'profile.json';profile.save(path)
    loaded=Judgment.load(path)
    assert loaded.metadata['retains_examples'] and len(loaded._retained_examples)==4
