import numpy as np

def compute_error_for_line_given_points(b, m, points): #gets the value for Mean Squared Error (MSE)
    #Initialize it at 0
    total_error = 0
    #for every point
    for i in range(0, len(points)):
        #get the x value
        x = points[i,0]
        #get y value
        y = points[i, 1]
        #get the difference, square it, and add it to the total
        total_error += (y - (m * x + b)) ** 2
    
    #get the average  
    return total_error / float(len(points))

def gradient_descent_runner(points, starting_b, starting_m, learning_rate, num_iterations):
    #starting b and m values
    b = starting_b
    m = starting_m
    
    #gradient descent
    for i in range(num_iterations):
        #update b and m with the new more accurate b and m by performing this gradient step
        b, m = gradient_step(b, m, np.array(points), learning_rate)
        
    return [b,m]

def gradient_step(b_current, m_current, points,  learning_rate):
    #starting points for our gradients (slope)
    b_gradient = 0
    m_gradient = 0
    
    N = float(len(points))
    
    #after getting the error, it should tell us where should we next draw our line to minimize the error
    for i in range(0, len(points)):
        x = points[i,0]
        y = points[i,1]
        
        #direction with respect to b and m
        #computing partial derivatives of our error function
        b_gradient += (2/N) * -(y - ((m_current * x) + b_current))
        m_gradient += (2/N) * x * -(y - ((m_current * x) + b_current))
        
    #update our b and m values using our partial derivatives
    new_b = b_current - (learning_rate * b_gradient)
    new_m = m_current - (learning_rate * m_gradient)
    
    return [new_b, new_m]        

def run():
    #Step 1 - Collect our data
    points = np.genfromtxt('Linear Regression/data.csv', delimiter=',') #left column = hours studies | right column = test scores
    
    #Step 2 - Define our hyperparameters
    #how fast should our model converge? [converge means when you get the optimal result/line of best fit]
    learning_rate = 0.0001
    # y = mx + b (slope formula) (m = slope, b = y-intercept)
    initial_b = 0
    initial_m = 0
    num_iterations = 1000 #how much do we want to train this model
    
    #Step 3 - Train our model
    print("Starting gradient descent at b = {0}, m = {1}, error = {2}".format(initial_b, initial_m, compute_error_for_line_given_points(initial_b, initial_m, points)))
    
    [b, m] = gradient_descent_runner(points, initial_b, initial_m, learning_rate, num_iterations)
    print("Ending point at num of iterations = {0}, b = {1}, m = {2}, error = {3}".format(num_iterations, b, m, compute_error_for_line_given_points(b, m, points)))
    
if __name__ == '__main__':
    run()