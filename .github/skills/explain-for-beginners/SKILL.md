---
name: explain-for-beginners
description: 'Explain code line-by-line for absolute beginners with zero programming background. Use when: user asks to explain code, walk through code, what does this code do, explain syntax, beginner explanation, zero-base explanation, 零基础讲解, 逐行解释, 代码讲解. Covers any language: Python, C++, Java, JavaScript, TypeScript, Rust, Go, etc. Produces structured explanations with syntax tables, identifier breakdowns, analogies, and flow diagrams.'
argument-hint: 'The code or file to explain (optional — uses current editor context if omitted)'
---

# Explain Code for Beginners

## Purpose

Produce a thorough, zero-assumption explanation of any code snippet or file.
The reader is assumed to know **nothing** about the language or domain.

---

## When to Load This Skill

- User says: "explain this code", "walk me through", "what does X mean", "I'm a beginner"
- User writes in Chinese: "逐行讲解", "零基础", "帮我看看这段代码"
- User asks about specific syntax they don't understand
- User wants to understand an unfamiliar codebase

---

## Output Structure

Always produce explanations in **this exact order**. Adjust depth to the complexity of the code.

### 1. Big Picture (鸟瞰)

Start with a 3–5 sentence plain-language summary:

```
这段代码在干什么？（What does this code do?）
```

- State the file/module's **single responsibility** in one sentence
- Name the key "actors" (classes, functions, data structures)
- Give a real-world analogy if possible

> Example analogy: "This file is like a **phone book** — you look up a name and get back a contact. Here, you look up an environment name and get back a runnable simulation."

---

### 2. Import / Dependency Section

For each import line:

| What was imported | Which module/file it came from | Why it's needed here |
|-------------------|-------------------------------|----------------------|
| `dataclass` | Python built-in `dataclasses` | Auto-generates `__init__` |

Explain the **module** briefly before explaining what's taken from it.

---

### 3. Line-by-Line Walkthrough

For each logical block (not necessarily each physical line):

#### Format per block

```
### [Section title — e.g., "Class Definition", "Constructor", "Factory Function"]

[Code block — copy the actual code]
```

Then explain:

1. **Syntax keyword** — what the keyword itself means in this language
2. **Identifier name** — break down the name (`env_cfg_cls` → `env` + `cfg` + `cls`)
3. **Type annotation / signature** — what the types mean
4. **Behavior** — what actually happens at runtime
5. **Why** — why is it written this way, what problem does it solve

---

### 4. Identifier Quick-Reference Table

After finishing the walkthrough, produce a table of every non-trivial identifier:

| Identifier | Kind | Meaning |
|------------|------|---------|
| `_envs` | module-level dict | Private global registry mapping env name → metadata |
| `TEnvCfg` | TypeVar | Generic placeholder bounded to `EnvCfg` subclasses |

---

### 5. Syntax Cheat-Sheet (language-specific)

A table of every syntax pattern encountered:

| Syntax | Language | Meaning |
|--------|----------|---------|
| `x: int` | Python | Type annotation (hint only, not enforced) |
| `Type[C]` | Python typing | C the class itself, not an instance |
| `auto x = ...` | C++ | Compiler infers type of x |
| `const T&` | C++ | Const reference, no copy |

---

### 6. Cross-Language Comparison (when helpful)

When a concept is language-specific and hard to grasp, show the equivalent in **another language the user might know**:

```python
# Python — decorator
@registry.env("cartpole", "np")
class CartPoleEnv(NpEnv): ...
```

```cpp
// C++ — equivalent registration
registry["cartpole"]["np"] = []() { return new CartPoleEnv(); };
```

```javascript
// JavaScript — equivalent factory
registry["cartpole"] = () => new CartPoleEnv(new CartPoleCfg());
```

---

### 7. Flow Diagram

For any code with control flow, loops, or multi-step processes, include a Mermaid diagram.

**For registration / factory patterns:**

```mermaid
flowchart LR
    A[Register config] --> B[Register impl class]
    B --> C[_envs dict]
    C --> D[make() factory]
    D --> E[✅ env instance]
```

**For function execution flow:**

```mermaid
flowchart TD
    START([call make]) --> A{name in _envs?}
    A -- No --> ERR[❌ ValueError]
    A -- Yes --> B[create cfg instance]
    B --> C[validate cfg]
    C --> D[create env instance]
    D --> END([✅ return env])
```

Add a short paragraph **below each diagram** explaining what it shows.

---

## Language-Specific Guidance

### Python

| Concept | How to Explain |
|---------|---------------|
| `@decorator` | "Wraps the function/class — runs extra code before/after" |
| `self` | "The object calling this method; like `this` in C++/Java" |
| `Optional[T]` | "Either T or None — the function might return nothing" |
| `Type[C]` | "C the class itself, not an object made from C" |
| `field(default_factory=...)` | "Don't share one default object; make a new one per instance" |
| `TypeVar` | "A placeholder type — like a generic `<T>` in C++/Java" |
| `**kwargs` | "A dict of extra keyword arguments" |

### C++ / C

| Concept | How to Explain |
|---------|---------------|
| `virtual` / `= 0` | "Must be overridden by subclass — like `@abstractmethod` in Python" |
| `const T&` | "Pass by reference, but promise not to modify it" |
| `std::shared_ptr<T>` | "Smart pointer — auto-deletes when no one uses it" |
| `template<typename T>` | "Generic — like Python's TypeVar or Java's `<T>`" |
| `std::map<K,V>` | "Like Python's `dict` / Java's `HashMap`" |
| `auto` | "Compiler figures out the type — like Python (no annotation needed)" |
| `->` (return type) | "Trailing return type, equivalent to `-> T` in Python" |

### JavaScript / TypeScript

| Concept | How to Explain |
|---------|---------------|
| `const` / `let` | "const = can't reassign; let = can reassign" |
| `=>` arrow function | "Shorthand for function, and captures outer `this`" |
| `interface` (TS) | "Contract — any object matching this shape is valid" |
| `?:` optional (TS) | "Like Python's `Optional[T]` — field may be missing" |
| `async/await` | "Pause here and wait for async result before continuing" |
| `...spread` | "Expand array/object in-place" |

### Java

| Concept | How to Explain |
|---------|---------------|
| `abstract class` | "Can't instantiate directly — must subclass" |
| `interface` | "Pure contract — all methods must be implemented" |
| `<T extends Base>` | "Generic bounded to Base — like Python's `TypeVar(bound=Base)`" |
| `static` | "Belongs to the class, not any instance" |
| `@Override` | "Tells compiler this method replaces parent's version" |

### Rust

| Concept | How to Explain |
|---------|---------------|
| `fn foo() -> T` | "Function returning T — like Python's `def foo() -> T:`" |
| `impl Trait for Type` | "Implement an interface/protocol for a type" |
| `Option<T>` | "Either `Some(value)` or `None` — like Python's `Optional[T]`" |
| `&str` vs `String` | "Borrowed string slice vs owned heap string" |
| `match` | "Like Python's `match`/`case` or C's `switch`, but exhaustive" |
| `#[derive(...)]` | "Like Python's `@dataclass` — auto-generate trait implementations" |

---

## Explanation Tone Rules

1. **No assumed knowledge** — if a term appears, explain it
2. **Name breakdown** — always split identifiers: `env_cfg_cls` → `env` + `cfg` + `cls`
3. **Analogy first** — lead with a real-world comparison before technical definition
4. **Show ≠ tell** — always include a short code example alongside the explanation
5. **Warn about traps** — highlight common gotchas with a ⚠️ marker
6. **Chinese friendly** — if the user wrote in Chinese, mix Chinese labels into section headers

---

## Anti-Patterns to Avoid

- ❌ "This function does X" without explaining **how** or **why**
- ❌ Skipping type annotations ("it's just a hint, ignore it")
- ❌ Only explaining what the code does, not what each **word** means
- ❌ Using jargon like "polymorphism" without immediately explaining it
- ❌ Omitting the flow diagram for multi-step logic

---

## Minimal Example Output Shape

```markdown
## 一、整体作用（Big Picture）
[3句话说清楚这段代码干什么]

## 二、导入部分（Imports）
[表格]

## 三、逐行讲解（Line-by-Line）

### 第 X 行：[标题]
[代码块]
[解释]

## 四、标识符速查表（Identifiers）
[表格]

## 五、语法速查表（Syntax Cheat-Sheet）
[表格]

## 六、流程图（Flow Diagram）
[mermaid]
[图说明]
```
