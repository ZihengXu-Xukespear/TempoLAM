"""Single-environment callback for the official RoboDojo evaluator."""
def eval_one_episode(TASK_ENV,model_client):
    model_client.call(func_name="reset")
    while not TASK_ENV.is_episode_end():
        model_client.call(func_name="update_obs",obs=TASK_ENV.get_obs())
        actions=model_client.call(func_name="get_action")
        for index,action in enumerate(actions):
            TASK_ENV.take_action(action)
            model_client.call(func_name="record_executed",obs=index)
            if TASK_ENV.is_episode_end():break
            model_client.call(func_name="update_obs",obs=TASK_ENV.get_obs())
