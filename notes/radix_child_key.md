# `child_key`：子节点按第一页索引

对应代码：`python/zsgl/mem_cache/radix_cache.py` 的 `RadixKey.child_key`、`_match_len`、`RadixCache._split_node`。

## 结论

- `children` 这个 dict 的 key **只取第一页**（开头 `page_size` 个 token），节点再长也一样。
- `child_key` 决定走**哪个**子节点，`_match_len` 决定**命中多少**。
- split 时不用专门删掉旧的子节点：前半段的 `child_key` 和原节点相同，赋值会直接覆盖。

## 1. 两个都叫 key 的东西

`page_size=4`，一个节点存了 12 个 token：

```text
node.key         = [1,2,3,4, 5,6,7,8, 9,10,11,12]   完整内容
child_key(4)     = (1,2,3,4)                        只有第一页
parent.children  = {(1,2,3,4): node}
```

| | 是什么 | 长度 |
|---|---|---|
| `node.key` | 节点存的完整 token（`RadixKey`） | `page_size` 的整数倍 |
| `child_key(page_size)` | `children` 里的索引，必须 hashable | 固定一页 |

`child_key` 的四种结果：

| | 没有 `extra_key` | `extra_key="a"` |
|---|---|---|
| `page_size=1` | `1` | `("a", 1)` |
| `page_size=4` | `(1,2,3,4)` | `("a", (1,2,3,4))` |

## 2. 为什么第一页就够了

同一个父节点下，不会有两个子节点的第一页相同。如果相同，它们就有公共前缀，插入时已经被 split 出一个共同的父节点了：

```text
不会出现：parent ──> [1,2,3,4, 5,6,7,8]
               └──> [1,2,3,4, 9,9,9,9]

会变成：  parent ──> [1,2,3,4] ──> [5,6,7,8]
                            └────> [9,9,9,9]
```

也不能拿整个 `node.key` 当索引：查 `[1,2,3,4,9,9,9,9]` 时会找不到 `[1,2,3,4,5,6,7,8]`，也就发现不了前 4 个相同。

## 3. split 时旧的子节点怎么去掉

`page_size=1`，把 `[1,2,3,4]` 在 2 处切开。前半段 `[1,2]` 的 `child_key` 还是 `1`：

```text
切之前：parent.children = {1: node}
赋值：  parent.children[newKey.child_key(page_size)] = newNode
切之后：parent.children = {1: newNode}
```

`node` 没有被删除，它截短成 `[3,4]`，重新挂到 `newNode` 下面。

`page_size>1` 时也成立，因为只在页边界上切，前半段至少有一整页，第一页不变。

## 4. 容易写错的地方

- `parent.children[newKey] = newNode`：用 `RadixKey` 对象当索引**不会报错**，但 `match_prefix` 按 `child_key` 找，永远找不到它；旧的 `node` 也还留在索引 `1` 上。
- `child_key` 返回 list：不是 hashable 的，会报 `unhashable type: 'list'`，要转成 tuple。
- 切片时丢了 `extra_key`：不同命名空间的 `child_key` 会变得相同，互相命中对方的 KV。
