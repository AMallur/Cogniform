import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from cogniform import Judgment, Demonstration, CallableModel, OpenAIModel, AnthropicModel, evaluate, split_demonstrations
from cogniform.cli import main

EX=Path(__file__).resolve().parents[1]/'examples'

@pytest.fixture
def profile(): return Judgment.learn(EX/'demonstrations.json')

def test_held_out(profile):
    report=evaluate(profile,json.loads((EX/'heldout.json').read_text()))
    assert report.accuracy==1 and report.coverage==1 and report.baseline_accuracy==.5

def test_decision(profile):
    r=profile.apply({'risk':'low','missed_deadlines':4,'alternative':True})
    assert r.decision=='replace' and r.evidence and not r.abstained

def test_missing(profile): assert profile.apply({}).abstained

def test_out_of_range(profile): assert profile.apply({'risk':'low','missed_deadlines':99,'alternative':True}).abstained

def test_unseen_category(profile): assert profile.apply({'risk':'unknown','missed_deadlines':4,'alternative':True}).abstained

def test_wrong_type(profile): assert profile.apply({'risk':'low','missed_deadlines':'four','alternative':True}).abstained

def test_roundtrip(profile,tmp_path):
    p=tmp_path/'profile.json';profile.save(p);loaded=Judgment.load(p)
    assert profile.profile_id==loaded.profile_id and profile.rules()==loaded.rules()
    assert loaded.apply({'risk':'high'}).decision=='escalate'

def test_callable(profile):
    r=profile.apply('A low risk supplier missed 4 deadlines; alternative available',model=CallableModel(lambda s,u:'{"risk":"low","missed_deadlines":4,"alternative":true}'))
    assert r.decision=='replace'

@pytest.mark.parametrize('bad',['[]','{"invented":1}','{"missed_deadlines":"4"}','not json'])
def test_bad_model(profile,bad):
    with pytest.raises(ValueError): profile.apply('text',model=CallableModel(lambda s,u:bad))

def test_tie():
    j=Judgment.learn([Demonstration({'x':1},'a'),Demonstration({'x':1},'b')],min_confidence=0)
    assert j.apply({'x':1}).abstained

def test_low_support():
    j=Judgment.learn([Demonstration({'x':1},'a')]);assert j.apply({'x':1}).abstained

def test_split():
    rows=[Demonstration({'x':i},'a') for i in range(5)]*2
    a,b=split_demonstrations(rows);assert not {r.facts['x'] for r in a}&{r.facts['x'] for r in b}
    assert len(a)+len(b)==10

def test_no_answers():
    j=Judgment.learn([Demonstration({'x':1},'a')]);r=evaluate(j,[Demonstration({'x':1},'a')]);assert r.coverage==0 and r.selective_accuracy is None

def test_cli(tmp_path,capsys):
    p=tmp_path/'profile.json';assert main(['learn',str(EX/'demonstrations.json'),'-o',str(p)])==0
    capsys.readouterr();assert main(['apply',str(p),str(EX/'situation.json')])==0
    assert json.loads(capsys.readouterr().out)['decision']=='replace'

def test_openai_adapter():
    client=NS(chat=NS(completions=NS(create=lambda **kwargs:NS(choices=[NS(message=NS(content='{}'))]))))
    assert OpenAIModel(client,'test').complete('s','u')=='{}'

def test_anthropic_adapter():
    client=NS(messages=NS(create=lambda **kwargs:NS(content=[NS(type='text',text='{}')])))
    assert AnthropicModel(client,'test').complete('s','u')=='{}'

def test_missing_learned_branch():
    rows=[Demonstration({'x':v},label) for v,label in [(0,'a'),(1,'a'),(2,'b'),(3,'b'),(None,'c'),(None,'c')]]
    j=Judgment.learn(rows);assert j.apply({}).decision=='c'

def test_invalid_tree(profile,tmp_path):
    p=tmp_path/'bad.json';d=profile.to_dict();d['root']['counts']={'x':1};p.write_text(json.dumps(d))
    with pytest.raises(ValueError): Judgment.load(p)
