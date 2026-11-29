//! Tests: run small programs and compare their output with what real Python prints.

use crate::{ErrorKind, Host, run};
use std::string::String;
use std::vec::Vec;

/// A pretend system: collects printed text, answers input() from a list,
/// keeps files in memory.
struct TestHost {
    out: String,
    inputs: Vec<&'static str>,
    fs: crate::memfs::MemoryFs,
}

impl Host for TestHost {
    fn call(&mut self, module: &str, function: &str, args: &[crate::Value]) -> Result<crate::Value, String> {
        self.fs.call(module, function, args)
    }
    fn print(&mut self, text: &str) {
        self.out.push_str(text);
    }
    fn input(&mut self, prompt: &str) -> Option<String> {
        self.out.push_str(prompt);
        if self.inputs.is_empty() {
            return None;
        }
        let line = self.inputs.remove(0);
        self.out.push_str(line);
        self.out.push('\n');
        Some(line.into())
    }
}

fn output(src: &str, inputs: &[&'static str]) -> String {
    output_with(src, inputs, &[])
}

/// Like `output`, with capabilities (e.g. ["files"]).
fn output_with(src: &str, inputs: &[&'static str], caps: &[&str]) -> String {
    let mut host = TestHost { out: String::new(), inputs: inputs.to_vec(), fs: crate::memfs::MemoryFs::new() };
    if let Err(e) = run(src, &mut host, caps) {
        host.out.push_str(&std::format!("<error: {e}>"));
    }
    host.out
}

#[test]
fn arithmetic_and_printing() {
    assert_eq!(output("print(1 + 2 * 3, 7 / 2, 7 // 2, -7 // 2, 7 % 3, -7 % 3, 2 ** 10)", &[]), "7 3.5 3 -4 1 2 1024\n");
    assert_eq!(output("print(0.1 + 0.2, 48.0, 1e20, 3.0 * 2)", &[]), "0.30000000000000004 48.0 1e+20 6.0\n");
    assert_eq!(output("print(True, None, 'hi', [1, 'a', 2.5], {'x': 1})", &[]), "True None hi [1, 'a', 2.5] {'x': 1}\n");
    assert_eq!(output("print('a', 'b', sep='-', end='!\\n')", &[]), "a-b!\n");
}

#[test]
fn control_flow_and_functions() {
    let src = "
def fact(n):
    if n <= 1:
        return 1
    return n * fact(n - 1)

total = 0
for i in range(1, 6):
    if i == 3:
        continue
    total += i
print(fact(10), total)

n = 0
while True:
    n += 1
    if n > 4:
        break
print(n)
";
    assert_eq!(output(src, &[]), "3628800 12\n5\n");
}

#[test]
fn strings_lists_dicts() {
    let src = "
words = 'the quick brown fox'.split()
print(len(words), words[-1].upper(), ', '.join(words[:2]))
nums = [3, 1, 2]
nums.append(5)
nums.sort()
print(nums, sum(nums), max(nums), min(nums), sorted(nums, reverse=True))
squares = [x * x for x in range(6) if x % 2 == 0]
print(squares)
ages = {'ann': 30, 'bob': 25}
ages['cy'] = 41
for name, age in sorted(ages.items()):
    print(name, age)
print('bob' in ages, ages.get('zed', 0), list(ages.keys()))
a, b = 1, 2
a, b = b, a
print(a, b)
print('hello'[1:4], 'x'.rjust(3, '.'), 'abc'.ljust(5) + '|')
";
    assert_eq!(
        output(src, &[]),
        "4 FOX the, quick\n[1, 2, 3, 5] 11 5 1 [5, 3, 2, 1]\n[0, 4, 16]\nann 30\nbob 25\ncy 41\nTrue 0 ['ann', 'bob', 'cy']\n2 1\nell ..x abc  |\n"
    );
}

#[test]
fn fstrings() {
    let src = "
x = 3.14159
name = 'ainos'
print(f'{name.upper()} pi={x:.2f} [{name:>8}] [{name:<8}] [{7:03d}] {{literal}} {x * 2:.1f}')
print(f'{1234567:,} {0.25:.0%}')
";
    assert_eq!(output(src, &[]), "AINOS pi=3.14 [   ainos] [ainos   ] [007] {literal} 6.3\n1,234,567 25%\n");
}

#[test]
fn exceptions() {
    let src = "
def safe_div(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return 'cannot divide by zero'

print(safe_div(6, 3), safe_div(1, 0))
try:
    int('abc')
except ValueError as e:
    print('bad number:', e)
try:
    raise ValueError('custom')
except Exception as e:
    print('caught', e)
";
    assert_eq!(output(src, &[]), "2.0 cannot divide by zero\nbad number: invalid literal for int() with base 10: 'abc'\ncaught custom\n");
}

#[test]
fn the_calculator_from_the_walkthrough() {
    let src = r#"
def calc(a, op, b):
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0:
            return "error: division by zero"
        return a / b
    return "error: unknown operator " + op

print("Ainos Calculator. Type: 2 + 3   (or 'quit')")
while True:
    line = input("> ").strip()
    if line == "quit":
        break
    parts = line.split()
    if len(parts) != 3:
        print("Please type: number operator number")
    else:
        print(calc(float(parts[0]), parts[1], float(parts[2])))
"#;
    assert_eq!(
        output(src, &["12 * 4", "1 / 0", "hello", "quit"]),
        "Ainos Calculator. Type: 2 + 3   (or 'quit')\n> 12 * 4\n48.0\n> 1 / 0\nerror: division by zero\n> hello\nPlease type: number operator number\n> quit\n"
    );
}

#[test]
fn clear_errors_for_unsupported_code() {
    let check = |src: &str| crate::check(src).unwrap_err().to_string();
    assert!(check("import socket\nprint(1)").contains("'import socket' is not available in SeedOS programs"));
    assert!(check("class A:\n    pass").contains("classes are not supported"));
    assert!(check("if x\n    print(1)").contains("expected ':'"));
    assert!(output("print(y)", &[]).contains("NameError: name 'y' is not defined"));
    assert!(output("x = [1]\nprint(x[5])", &[]).contains("line 2: IndexError"));
}

#[test]
fn math_module() {
    let src = "
import math
from math import sqrt, pi as PI
print(math.sqrt(16), sqrt(2), round(PI, 5), math.floor(-2.5), math.ceil(2.1))
print(math.factorial(10), math.gcd(12, 18), math.isqrt(17), math.pow(2, 10), math.fabs(-3))
print(round(math.sin(math.pi / 2), 6), round(math.log(100, 10), 6), math.log2(8), math.hypot(3, 4))
print(math.isclose(0.1 + 0.2, 0.3), math.degrees(math.pi), math.inf > 10 ** 300)
try:
    math.sqrt(-1)
except ValueError as e:
    print('error:', e)
";
    assert_eq!(
        output(src, &[]),
        "4.0 1.4142135623730951 3.14159 -3 3\n3628800 6 4 1024.0 3.0\n1.0 2.0 3.0 5.0\nTrue 180.0 True\nerror: math domain error\n"
    );
}

#[test]
fn random_module() {
    let src = "
import random
from random import randint, choice
random.seed(42)
rolls = [randint(1, 6) for i in range(200)]
print(min(rolls) >= 1, max(rolls) <= 6, len(set_of(rolls)) == 6)
print(choice(['a', 'b', 'c']) in ['a', 'b', 'c'], 0 <= random.random() < 1)
items = [1, 2, 3, 4, 5]
random.shuffle(items)
print(sorted(items) == [1, 2, 3, 4, 5], len(random.sample(items, 3)))
r = random.randrange(10, 20, 2)
print(r in [10, 12, 14, 16, 18], 2.0 <= random.uniform(2, 3) <= 3.0)
";
    let src = src.replace("set_of(rolls)", "list(dict([(r, 0) for r in rolls]).keys())");
    assert_eq!(output(&src, &[]), "True True True\nTrue True\nTrue 3\nTrue True\n");
}

#[test]
fn string_sys_time_modules() {
    let src = "
import string, sys, time
print(string.digits, len(string.ascii_letters), string.punctuation[:5])
start = time.time()
time.sleep(0)
print(time.time() >= start)
print('before exit')
sys.exit()
print('never printed')
";
    let mut host = TestHost { out: String::new(), inputs: Vec::new(), fs: crate::memfs::MemoryFs::new() };
    let err = run(src, &mut host, &[]).unwrap_err();
    assert_eq!(host.out, "0123456789 52 !\"#$%\nTrue\nbefore exit\n");
    assert_eq!(err.kind, ErrorKind::Stopped);
}

#[test]
fn unavailable_imports_are_explained() {
    let msg = crate::check("import socket\nprint(1)").unwrap_err().to_string();
    assert_eq!(msg, "line 1: SyntaxError: 'import socket' is not available in SeedOS programs. Available: math, random, time, sys, string, os");
    assert!(crate::check("from os.path import join").is_ok());
    assert!(crate::check("import xml.dom").unwrap_err().message.contains("'import xml.dom' is not available"));
    assert!(output("from math import nope", &[]).contains("ImportError: cannot import name 'nope' from 'math'"));
}

#[test]
fn main_guard_works() {
    let src = "def main():\n    print('hi')\n\nif __name__ == '__main__':\n    main()\n";
    assert_eq!(output(src, &[]), "hi\n");
}

#[test]
fn endless_loops_are_stopped() {
    let mut host = TestHost { out: String::new(), inputs: Vec::new(), fs: crate::memfs::MemoryFs::new() };
    let err = crate::run_with_limit("while True:\n    pass", &mut host, &[], 10_000).unwrap_err();
    assert!(matches!(err.kind, ErrorKind::Runtime(_)) && err.message.contains("step limit"));
}

#[test]
fn input_end_stops_the_program() {
    let mut host = TestHost { out: String::new(), inputs: Vec::new(), fs: crate::memfs::MemoryFs::new() };
    let err = run("x = input('? ')", &mut host, &[]).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Stopped);
}

#[test]
fn files_with_open() {
    let src = "
with open('notes.txt', 'w') as f:
    f.write('first line\\n')
    f.write('second line\\n')
with open('notes.txt') as f:
    print(repr(f.read()))
f = open('notes.txt', 'a')
f.write('third\\n')
f.close()
for line in open('notes.txt'):
    print(line.strip())
lines = open('notes.txt').readlines()
print(len(lines), lines[0].strip())
try:
    open('missing.txt')
except FileNotFoundError as e:
    print('missing:', e)
";
    assert_eq!(
        output_with(src, &[], &["files"]),
        "'first line\\nsecond line\\n'\nfirst line\nsecond line\nthird\n3 first line\nmissing: [Errno 2] No such file or directory: '/missing.txt'\n"
    );
}

#[test]
fn os_module() {
    let src = "
import os
from os.path import join, splitext
os.mkdir('home')
os.makedirs('home/docs/old', exist_ok=True)
open(join('home', 'a.txt'), 'w').write('hello')
print(sorted(os.listdir('home')), os.path.exists('home/a.txt'), os.path.isdir('home/docs'), os.path.getsize('home/a.txt'))
os.rename('home/a.txt', 'home/docs/b.txt')
os.chdir('home/docs')
print(os.getcwd(), os.listdir(), os.path.basename('/x/y/z.py'), os.path.dirname('/x/y/z.py'), splitext('report.final.txt'))
os.remove('b.txt')
os.rmdir('old')
print(os.listdir('.'), os.name, os.sep)
try:
    os.mkdir('/home')
except FileExistsError:
    print('exists')
try:
    os.remove('/nope')
except OSError as e:
    print('oserror ok')
";
    assert_eq!(
        output_with(src, &[], &["files"]),
        "['a.txt', 'docs'] True True 5\n/home/docs ['b.txt', 'old'] z.py /x/y ['report.final', '.txt']\n[] posix /\nexists\noserror ok\n"
    );
}

#[test]
fn files_need_permission() {
    let out = output("open('x.txt', 'w')", &[]);
    assert!(out.contains("PermissionError") && out.contains("needs \"files\""), "{out}");
    let out = output("import os\nprint(os.listdir())", &[]);
    assert!(out.contains("PermissionError"), "{out}");
    // Pure path helpers need no permission.
    assert_eq!(output("import os\nprint(os.path.join('a', 'b'))", &[]), "a/b\n");
}

#[test]
fn missing_import_found_before_running() {
    // The use is after input(), where a test run would stop.
    let src = "x = input('move: ')\nif x == 'w':\n    print(random.randint(1, 6))\n";
    let e = crate::check(src).unwrap_err();
    assert_eq!(e.line, 3);
    assert!(e.to_string().contains("import random"), "{e}");
    // Imported (any style) or the program's own name: fine.
    assert!(crate::check(&alloc::format!("import random\n{src}")).is_ok());
    assert!(crate::check("import random as r\nprint(r.random())\n").is_ok());
    assert!(crate::check("from random import randint\nprint(randint(1, 2))\n").is_ok());
    assert!(crate::check("def f(time):\n    return time + 1\nprint(f(1))\n").is_ok());
    assert!(crate::check("string = 'abc'\nprint(string.upper())\n").is_ok());
    // `from math import sqrt` doesn't make `math` itself usable.
    assert!(crate::check("from math import sqrt\nprint(math.pi)\n").is_err());
}

#[test]
fn missing_argument_says_how_to_call() {
    let out = output("import random\nprint(random.randint(6))\n", &[]);
    assert!(out.contains("random.randint() got 1 argument; use random.randint(low, high)"), "{out}");
}

#[test]
fn eval_works_out_expressions() {
    let src = "e = input('> ')\ntry:\n    print(eval(e))\nexcept ZeroDivisionError:\n    print('div by zero')\nexcept Exception as err:\n    print('bad:', err)\n";
    assert_eq!(output(src, &["2 + 3 * 4"]), "> 2 + 3 * 4\n14\n");
    assert_eq!(output(src, &["2**10"]), "> 2**10\n1024\n");
    assert_eq!(output(src, &["(1+2)/4"]), "> (1+2)/4\n0.75\n");
    assert_eq!(output(src, &["1/0"]), "> 1/0\ndiv by zero\n");
    assert!(output(src, &["2 +"]).contains("bad:"));
    assert!(output(src, &["x = 1"]).contains("bad:"));
}

#[test]
fn unknown_names_found_before_running() {
    let e = crate::check("x = input()\nprint(exec(x))\n").unwrap_err();
    assert!(e.to_string().contains("'exec' is not defined"), "{e}");
    assert!(crate::check("x = input()\nprint(eval(x))\n").is_ok());
    assert!(crate::check("def main():\n    helper()\ndef helper():\n    print(1)\nif __name__ == '__main__':\n    main()\n").is_ok());
    assert!(crate::check("try:\n    pass\nexcept Exception as e:\n    print(e)\n").is_ok());
    for src in ["print([x * 2 for x in range(3)])\n", "f = lambda a: a + 1\nprint(f(1))\n"] {
        if let Err(e) = crate::check(src) {
            panic!("{src:?}: {e}");
        }
    }
}

#[test]
fn import_screen_is_allowed_with_the_capability() {
    let src = "import screen\nprint(type(screen))\n";
    assert!(output_with(src, &[], &["screen"]).contains("module"), "{}", output_with(src, &[], &["screen"]));
    assert!(output(src, &[]).contains("ImportError"));
}
