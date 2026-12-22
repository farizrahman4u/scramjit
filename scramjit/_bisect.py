"""The bisect module's functions as the loops they are: bisect_left, bisect_right (and bisect), insort_left and insort_right
(and insort), called through the module (bisect.bisect_right, or the module under another name) or by a name imported from it.

A call is replaced by a binary search written in Python, put just before the statement that makes it, so the search
compiles for every sequence the compiler indexes: lists passed in or made here, lists that grow, numpy arrays. It is
CPython's own search (Modules/_bisectmodule.c): mid = (lo + hi) // 2, bisect_right asks x < a[mid] and bisect_left
a[mid] < x; lo < 0 raises ValueError; hi left out, None or -1 is len(a). insort is the search, then a.insert(lo, x).

Only where moving the call before its statement changes nothing Python does: the sequence is a name or an attribute
of one, the call isn't under a condition (and, or, if-else, a comprehension, a lambda), the statement is an assignment,
an expression, a return, an if, a for (its iterable) or an assert, and nothing else it evaluates calls anything but len,
min, max, abs, int, float, bool or range. insort is a statement of its own. key= isn't lowered. Otherwise the call is
left as it is (and doesn't compile)."""

import ast
import bisect

FUNCTIONS = {'bisect_left': ('left', False), 'bisect_right': ('right', False), 'bisect': ('right', False),
             'insort_left': ('left', True), 'insort_right': ('right', True), 'insort': ('right', True)}
BY_OBJECT = {getattr(bisect, name): kind for name, kind in FUNCTIONS.items()}
PURE = {'len', 'min', 'max', 'abs', 'int', 'float', 'bool', 'range'}


class Bisect(ast.NodeTransformer):
    """Lowers bisect's calls in a function. local: the names the function binds; globals_: its module's names."""

    def __init__(self, local, globals_):
        self.local, self.globals = local, globals_
        self.n = 0

    def fresh(self, what):
        self.n += 1
        return f'_sjb_{what}_{self.n}'

    def which(self, call):
        """(side, inserts) if this is a call of one of bisect's functions, else None."""
        if not isinstance(call, ast.Call):
            return None
        f = call.func
        if isinstance(f, ast.Name) and f.id not in self.local:
            try:
                return BY_OBJECT.get(self.globals.get(f.id))
            except TypeError:                           # an unhashable global
                return None
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id not in self.local \
                and self.globals.get(f.value.id) is bisect:
            return FUNCTIONS.get(f.attr)
        return None

    def parts(self, call):
        """(a, x, lo, hi) of the call, lo and hi None where left out; None if it has other arguments or key=."""
        if any(isinstance(a, ast.Starred) for a in call.args) or not 2 <= len(call.args) <= 4:
            return None
        got = list(call.args) + [None] * (4 - len(call.args))
        for k in call.keywords:
            if k.arg not in ('lo', 'hi') or got[('lo', 'hi').index(k.arg) + 2] is not None:
                return None
            got[('lo', 'hi').index(k.arg) + 2] = k.value
        a = got[0]
        while isinstance(a, ast.Attribute):
            a = a.value
        if not isinstance(a, ast.Name):
            return None
        return got

    def search(self, call, side, inserts, at):
        """The statements that do the call, and the name its value is in."""
        a, x, lo, hi = self.parts(call)
        load = lambda v: ast.Name(v, ast.Load())
        store = lambda v: ast.Name(v, ast.Store())
        vlo, vhi, vx, vmid = self.fresh('lo'), self.fresh('hi'), self.fresh('x'), self.fresh('mid')
        seq = lambda: _copy(a)
        length = lambda: ast.Call(ast.Name('len', ast.Load()), [seq()], [])
        out = [ast.Assign([store(vx)], x)]
        out.append(ast.Assign([store(vlo)], lo if lo is not None else ast.Constant(0)))
        if hi is None or isinstance(hi, ast.Constant) and hi.value is None:
            out.append(ast.Assign([store(vhi)], length()))
        else:
            out.append(ast.Assign([store(vhi)], hi))
            out.append(ast.If(ast.Compare(load(vhi), [ast.Eq()], [ast.Constant(-1)]), [ast.Assign([store(vhi)], length())], []))
        out.append(ast.If(ast.Compare(load(vlo), [ast.Lt()], [ast.Constant(0)]), [fail('lo must be non-negative')], []))
        item = ast.Subscript(seq(), load(vmid), ast.Load())
        test = ast.Compare(load(vx), [ast.Lt()], [item]) if side == 'right' else ast.Compare(item, [ast.Lt()], [load(vx)])
        up = ast.Assign([store(vlo)], ast.BinOp(load(vmid), ast.Add(), ast.Constant(1)))
        down = ast.Assign([store(vhi)], load(vmid))
        body = [ast.Assign([store(vmid)], ast.BinOp(ast.BinOp(load(vlo), ast.Add(), load(vhi)), ast.FloorDiv(), ast.Constant(2))),
                ast.If(test, [down], [up]) if side == 'right' else ast.If(test, [up], [down])]
        out.append(ast.While(ast.Compare(load(vlo), [ast.Lt()], [load(vhi)]), body, []))
        if inserts:
            put = ast.Attribute(seq(), 'insert', ast.Load())
            out.append(ast.Expr(ast.Call(put, [load(vlo), load(vx)], [])))
        for s in out:                                       # new nodes stand where the call does; its arguments keep their places
            ast.copy_location(s, at)
            ast.fix_missing_locations(s)
        return out, vlo

    def calls(self, node, cond=False, found=None):
        """bisect's calls under node in the order Python makes them, each with whether it is under a condition."""
        found = [] if found is None else found
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.FunctionDef, ast.ClassDef)):
            cond = True
        for field, v in ast.iter_fields(node):
            later = isinstance(node, ast.IfExp) and field in ('body', 'orelse') or isinstance(node, ast.BoolOp) or \
                isinstance(node, ast.Compare) and field == 'comparators'
            for k, x in enumerate(v if isinstance(v, list) else [v]):
                if isinstance(x, ast.AST):
                    self.calls(x, cond or (later and (k > 0 or not isinstance(node, ast.BoolOp))), found)
        if self.which(node) is not None:
            found.append((node, cond))
        return found

    def others_pure(self, parts, mine):
        """Nothing these evaluate calls anything but bisect's functions (those in mine) and PURE builtins."""
        for p in parts:
            for n in ast.walk(p):
                if isinstance(n, ast.Call) and id(n) not in mine and not (
                        isinstance(n.func, ast.Name) and n.func.id in PURE and n.func.id not in self.local and n.func.id not in self.globals):
                    return False
        return True

    def statement(self, s):
        """s with bisect's calls done before it, or s as it is."""
        if isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Return, ast.Expr)):
            parts = [s.value] if s.value is not None else []
            if isinstance(s, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                parts += s.targets if isinstance(s, ast.Assign) else [s.target]
        elif isinstance(s, ast.If):
            parts = [s.test]
        elif isinstance(s, ast.For):
            parts = [s.iter]
        elif isinstance(s, ast.Assert):
            parts = [s.test] + ([s.msg] if s.msg is not None else [])
        else:
            return [s]
        found = [c for p in parts for c in self.calls(p)]
        if not found:
            return [s]
        whole = isinstance(s, ast.Expr) and len(found) == 1 and found[0][0] is s.value
        for call, cond in found:
            side, inserts = self.which(call)
            if cond or self.parts(call) is None or inserts and not whole:
                return [s]
        if not self.others_pure(parts, {id(c) for c, _ in found}):
            return [s]
        before, names = [], {}
        for call, _ in found:                               # inner calls first: an argument that is itself a search
            side, inserts = self.which(call)
            put = Put(names)
            call.args = [put.visit(a) for a in call.args]
            for k in call.keywords:
                k.value = put.visit(k.value)
            done, v = self.search(call, side, inserts, call)
            before += done
            names[id(call)] = v
        if whole:
            return before
        s = Put(names).visit(s)
        return before + [s]

    def body(self, stmts):
        out = []
        for s in stmts:
            self.inner(s)
            out += self.statement(s)
        return out

    def inner(self, s):
        for field in ('body', 'orelse', 'finalbody'):
            v = getattr(s, field, None)
            if isinstance(v, list) and v and isinstance(v[0], ast.stmt):
                setattr(s, field, self.body(v))
        for h in getattr(s, 'handlers', None) or ():
            h.body = self.body(h.body)

    def visit_FunctionDef(self, f):
        f.body = self.body(f.body)
        return f


class Put(ast.NodeTransformer):
    """Each call that was done before its statement, replaced by the name its value is in."""

    def __init__(self, names):
        self.names = names

    def visit(self, n):
        if isinstance(n, ast.Call) and id(n) in self.names:
            return ast.copy_location(ast.Name(self.names[id(n)], ast.Load()), n)
        return super().visit(n)

    def visit_Call(self, n):
        if id(n) in self.names:
            return ast.copy_location(ast.Name(self.names[id(n)], ast.Load()), n)
        return self.generic_visit(n)


FAIL = '_sjb_value_error'      # fail(message): what the compiler emits as Python's ValueError(message), at the call's line


def fail(message):
    return ast.Expr(ast.Call(ast.Name(FAIL, ast.Load()), [ast.Constant(message)], []))


def failure(s):
    """The message, if s is a statement made by fail()."""
    if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name) and s.value.func.id == FAIL \
            and len(s.value.args) == 1 and isinstance(s.value.args[0], ast.Constant):
        return s.value.args[0].value
    return None


def _copy(node):
    import copy
    return copy.deepcopy(node)


def lower(fdef, local, globals_):
    """fdef with bisect's calls lowered (fdef itself if it makes none)."""
    if not any(isinstance(n, ast.Call) for n in ast.walk(fdef)):
        return fdef
    b = Bisect(local, globals_)
    if not any(b.which(n) is not None for n in ast.walk(fdef)):
        return fdef
    return b.visit(fdef)
