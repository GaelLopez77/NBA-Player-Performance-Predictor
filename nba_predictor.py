import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import nba_api

print ("NBA MVP Player Performance Predictor")
print("All libraries imported successfully")

from nba_api.stats.static import players
from nba_api.stats.endpoints import playergamelog

luka = players.find_players_by_full_name("Luka Doncic")
victor = players.find_players_by_full_name("Victor Wembanyama")

luka_id = luka[0]["id"]
victor_id = victor[0]["id"]

print("\n MVP Canditates Found")
print("Luka Doncic ID:", luka_id)
print("Victor Wembanyama:", victor_id)

season = "2026-27"

luka_games = playergamelog.PlayerGameLog(
    player_id=luka_id,
    season=season,
    season_type_all_star="Regular Season",
    timeout=60
).get_data_frames()[0]

victor_games = playergamelog.PlayerGameLog(
    player_id=victor_id,
    season=season,
    season_type_all_star="Regular Season",
    timeout=60
).get_data_frames()[0]

print("\n Lukas Last 10 Games")
print(luka_games[["GAME_DATE", "MATCHUP", "PTS", "REB", "AST"]].head(10))

print("\n Victors Last 10 Games")
print(victor_games[["GAME_DATE", "MATCHUP", "PTS", "REB", "AST"]].head(10))

luka_games.to_csv("luka_stats.csv", index=False)
victor_games.to_csv("victor_stats.csv", index=False)

print("\n Statistics saved Successfully")

from sklearn.linear_model import LinearRegression

def predict_player_points(games, player_name):
    features = games[["REB", "AST", "MIN"]].copy()
    target = games["PTS"]
    
    data = features.join(target).dropna()
    
    features = data[["REB", "AST", "MIN"]]
    target = data["PTS"]
    
    model = LinearRegression()
    model.fit(features, target)
    
    average_stats = features.mean().to_frame().T
    prediction = model.predict(average_stats)
    
    print("\n" + player_name + " POINTS PREDICTION")
    print("Estimated next-game points:", round(prediction[0], 1))
    
    return round(prediction[0], 1)
    
luka_prediction = predict_player_points(luka_games, "Luka Doncic")
victor_prediction = predict_player_points(victor_games, "Victor Wembanyama")

luka_average = luka_games["PTS"].head(10).mean()
victor_average = victor_games["PTS"].head(10).mean()

print("\nLAST 10 GAMES AVERAGE POINTS")
print("Luka Doncic:", round(luka_average, 1))
print("Victor:", round(victor_average, 1))

print("\nPLAYER COMPARISON")

if luka_average > victor_average:
    print("Luka The Don has the higher scoring average!")
elif victor_average > luka_average:
    print("Wemby the French Giant has a higher average!")
else:
    print("They have the same scoring average.")
    
print("\nNEXT GAME PREDICTION")

if luka_prediction > victor_prediction:
    print("Luka is estimated to score higher than victor next game!")
elif victor_prediction > luka_prediction:
    print("Victor is estimated to have the edge next game scoring more points")
else:
    print("Model predicts both players will score the same points.")
    

plt.figure(figsize=(10, 6))

luka_points = luka_games["PTS"].head(10).iloc[::-1].tolist()
victor_points = victor_games["PTS"].head(10).iloc[::-1].tolist()

game_numbers = list(range(1,11))

plt.plot(game_numbers, luka_points,
         marker="o", label="Luka Doncic")

plt.plot(game_numbers, victor_points,
         marker="o", label="Victor Wembanyama")
                
plt.scatter(11, luka_prediction,
            marker="*", s=200, label = "Luka Prediction")

plt.scatter(11, victor_prediction,
            marker="*", s=200, label = "Wembanyama Prediction")


plt.title("NBA Player Points - Last 10 Games")
plt.xlabel("Games (Game 11 = Prediction)")
plt.ylabel("Points Scored")
                    
plt.xticks(range(1,12))
plt.legend()
plt.grid(True)
                    
plt.show()






    
    
    

