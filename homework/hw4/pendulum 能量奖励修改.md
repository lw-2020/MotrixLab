#### pendulum 能量奖励修改

将能量部分奖励增大2*energy_reward 

将能量部分奖励减小0.5*energy_reward 

```
方案一：增大惩罚系数
energy_reward = - 5.0 * abs(total_energy - target_energy)
方案二：使用更陡峭的惩罚函数
energy_reward = - (total_energy - target_energy)**4
方案三：仅当能量低于目标时惩罚（鼓励“向上”摆）
if total_energy < target_energy:
    energy_reward = - (target_energy - total_energy)
else:
    energy_reward = 0.0
```