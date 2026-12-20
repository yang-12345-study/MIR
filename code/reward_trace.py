"""Observe each reward addition without changing its value or evaluation count."""
import ast
import inspect
import textwrap
import types


def label_for(expression):
    attributes={node.attr for node in ast.walk(expression) if isinstance(node,ast.Attribute)}
    names={node.id for node in ast.walk(expression) if isinstance(node,ast.Name)}
    for key in ['R_GOAL','R_CAUGHT','R_OOB','R_CRASH','R_TIMEOUT','goal_time_w','timeout_dist_w',
                'step_cost','align_w','progress_w','los_rate_goal_w','centerline_y_w','centerline_z_w',
                'safety_w','danger_dist_penalty_w','danger_w','ctrl_cost','jerk_cost_w',
                'aero_sat_cost','energy_cost']:
        if key in attributes:
            suffix=''
            if key in ['danger_dist_penalty_w','danger_w']:
                suffix='_p1' if 'd1' in names or 'los_rate_1' in attributes else '_p2'
            return key+suffix
    if {'uy','uz'}<=names:return 'full_input_quadratic'
    raise AssertionError('Unclassified reward expression: '+ast.dump(expression))


def instrument(instance,target):
    """Instrument a source-defined step, retaining all original arithmetic."""
    original=type(instance).step
    tree=ast.parse(textwrap.dedent(inspect.getsource(original)))
    labels=[]

    class Capture(ast.NodeTransformer):
        def visit_AugAssign(self,node):
            if not isinstance(node.target,ast.Name) or node.target.id!=target:return node
            assert isinstance(node.op,(ast.Add,ast.Sub))
            label=label_for(node.value);labels.append(label)
            name=f'_audit_component_{len(labels)}'
            assignment=ast.Assign(targets=[ast.Name(id=name,ctx=ast.Store())],value=node.value)
            update=ast.AugAssign(target=node.target,op=node.op,value=ast.Name(id=name,ctx=ast.Load()))
            sign=-1 if isinstance(node.op,ast.Sub) else 1
            record=ast.parse(f"self._audit_reward_terms[{label!r}] = self._audit_reward_terms.get({label!r}, 0.0) + ({sign}) * float({name})").body[0]
            return [assignment,update,record]

    tree=ast.fix_missing_locations(Capture().visit(tree))
    namespace=dict(original.__globals__)
    exec(compile(tree,'<reward_observation_only>','exec'),namespace)
    instance.step=types.MethodType(namespace['step'],instance)
    instance._audit_reward_terms={}
    return labels
